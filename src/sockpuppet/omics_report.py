"""Report for omics puppets: privacy and fidelity measured on samples.

Privacy: the samples are split in half; the omics model is refitted on one
half (train) and its puppet samples are compared with train and with the
held-out half. 50% of puppet samples closer to train means no memorization.
Distances use log-CPM (counts) or values (normal model) of the most variable
genes, standardized on train and holdout pooled.

Fidelity: per-gene means, the mean-variance relationship, zero fractions and
library sizes of real vs puppet, plus a PCA of the samples.
"""

from __future__ import annotations

import math

import numpy as np

from .config import PuppetConfig
from .omics import Matrix, effective_rank, extract, fit_model
from .report import (CSS, FIDELITY_LABEL, STATUS_ORDER, SYMBOL, _badge, _e, _excess_status, _se, nearest)

TOP_GENES = 2000
MAX_POINTS = 3000


def _log_expr(values: np.ndarray, counts: bool) -> np.ndarray:
    if not counts:
        return values
    lib = np.maximum(values.sum(axis=1, keepdims=True), 1.0)
    return np.log1p(values / lib * 1e6)


def matrix_holdout(mat: Matrix, config: PuppetConfig, rng: np.random.Generator) -> dict:
    m = config.matrix
    n = len(mat.sample_names)
    if n < 6:
        return {"skipped": f"only {n} samples; the holdout test needs at least 6"}
    sizes = np.unique(mat.groups.astype(str), return_counts=True)[1]
    if sizes.min() < 2:
        return {"skipped": "a group has a single sample, so no group can be split between train and holdout"}
    counts = m["model"] == "negative_binomial"
    expr = _log_expr(np.nan_to_num(mat.values), counts)
    genes = np.argsort(expr.var(axis=0))[::-1][:TOP_GENES]
    # With few samples each split is nearly all-or-nothing (6 vs 6 samples), so average many.
    splits = 30 if n <= 30 else 10 if n <= 100 else 5 if n <= 200 else 3
    shares = []
    for _ in range(splits):
        train, hold = _stratified_halves(mat.groups, rng)
        part = Matrix(mat.values[train], [mat.sample_names[i] for i in train], mat.groups[train], mat.genes)
        model = fit_model(part, config, rng)
        synth = _log_expr(model.sample(mat.groups[train], rng), counts)[:, genes]
        tr, ho = expr[train][:, genes], expr[hold][:, genes]
        pooled = np.vstack([tr, ho])
        mean, sd = pooled.mean(axis=0), pooled.std(axis=0)
        sd = np.where(sd > 0, sd, 1.0)
        z = lambda a: (a - mean) / sd  # noqa: E731
        d_tr, _ = nearest(z(synth), z(tr))
        d_ho, _ = nearest(z(synth), z(ho))
        shares.append(float((d_tr < d_ho).mean() + 0.5 * (d_tr == d_ho).mean()))
    share = float(np.mean(shares))
    # The splits reuse the same few samples, so they are far from independent: count at
    # most n/4 of them when turning their spread into a standard error (12 samples: 3).
    effective = max(1, min(len(shares), n // 4))
    se = _se(shares, math.sqrt(0.25 / (n // 2))) * math.sqrt(len(shares) / effective)
    status = _excess_status(share - 0.5, se, 0.05, 0.10)
    unclear = status == "good" and share - 0.5 > 0.10  # high, but too few samples to tell from chance
    if unclear:
        status = "warning"
    return {"samples": n, "splits": splits, "genes_compared": int(len(genes)),
            "memorization": {"closer_to_train_share": share, "per_split": shares, "status": status, "unclear": unclear}}


def _stratified_halves(groups: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Split samples in half within each group. A plain random split can put a whole
    group in train, and its puppet samples then look 'memorized' only because the
    holdout half has no sample of that group."""
    train, hold = [], []
    for level in np.unique(groups.astype(str)):
        members = rng.permutation(np.flatnonzero(groups.astype(str) == level))
        cut = len(members) // 2 + (rng.random() < 0.5 if len(members) % 2 else 0)
        train += list(members[:cut])
        hold += list(members[cut:])
    return np.array(train, dtype=int), np.array(hold, dtype=int)


def _subsample(n: int, rng: np.random.Generator) -> np.ndarray:
    return np.sort(rng.choice(n, min(n, MAX_POINTS), replace=False))


def _trend_agreement(mean_r, var_r, mean_p, var_p) -> float:
    """Correlation of the median variance in 20 mean bins: the mean-variance trend."""
    edges = np.quantile(mean_r, np.linspace(0, 1, 21))
    med = lambda m, v: [np.median(v[(m >= a) & (m <= b)]) if ((m >= a) & (m <= b)).any() else np.nan  # noqa: E731
                        for a, b in zip(edges[:-1], edges[1:])]
    a, b = np.array(med(mean_r, var_r)), np.array(med(mean_p, var_p))
    ok = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[ok], b[ok])[0, 1]) if ok.sum() > 2 else 0.0


def matrix_fidelity(real: Matrix, puppet: Matrix, counts: bool, rng: np.random.Generator,
                    level: str = "marginals") -> dict:
    er, ep = _log_expr(np.nan_to_num(real.values), counts), _log_expr(np.nan_to_num(puppet.values), counts)
    mean_r, mean_p = er.mean(axis=0), ep.mean(axis=0)
    var_r, var_p = er.var(axis=0), ep.var(axis=0)
    zero_r, zero_p = (real.values == 0).mean(axis=0), (puppet.values == 0).mean(axis=0)
    mean_corr = float(np.corrcoef(mean_r, mean_p)[0, 1])
    expressed = mean_r > np.quantile(mean_r, 0.1)
    var_corr = float(np.corrcoef(np.log1p(var_r[expressed]), np.log1p(var_p[expressed]))[0, 1])
    zero_diff = float(np.mean(np.abs(zero_r - zero_p)))
    lib_r, lib_p = np.nansum(real.values, axis=1), np.nansum(puppet.values, axis=1)

    def top(e):
        return np.argsort(e.var(axis=0))[::-1][:TOP_GENES]

    def pca_of(e, genes, center, pcs=None):
        x = e[:, genes] - center
        if pcs is None:
            pcs = np.linalg.svd(x, full_matrices=False)[2][:2].T
        return x @ pcs, pcs

    genes = top(er)
    real_pc, pcs = pca_of(er, genes, er[:, genes].mean(axis=0))
    if level == "shape":
        # Genes are decoupled at shape level, so the puppet is projected on its own axes.
        own = top(ep)
        puppet_pc, _ = pca_of(ep, own, ep[:, own].mean(axis=0))
    else:
        puppet_pc, _ = pca_of(ep, genes, er[:, genes].mean(axis=0), pcs)
    pca = {"real": real_pc.tolist(), "puppet": puppet_pc.tolist(), "own_axes": level == "shape",
           "real_groups": [str(g) for g in real.groups], "puppet_groups": [str(g) for g in puppet.groups]}

    def corr_mean(e):
        c = np.corrcoef(e[:, top(e)])  # each matrix on its own most variable genes
        return float(c[~np.eye(len(c), dtype=bool)].mean()) if len(c) > 1 else 1.0

    pick = _subsample(len(mean_r), rng)
    # Distribution-level agreement (what "shape" promises): sorted gene means and the
    # mean-variance trend. Gene-by-gene agreement is only promised from "marginals" up.
    dist_mean_corr = float(np.corrcoef(np.sort(mean_r), np.sort(mean_p))[0, 1])
    trend_corr = _trend_agreement(mean_r, var_r, mean_p, var_p)
    if level == "shape":
        score = min(dist_mean_corr, trend_corr) - abs(np.mean(zero_r) - np.mean(zero_p))
    else:
        score = min(mean_corr, var_corr) - zero_diff
    status = "good" if score >= 0.9 else "warning" if score >= 0.75 else "critical"
    return {
        "status": status, "level": level, "gene_mean_correlation": mean_corr, "gene_variance_correlation": var_corr,
        "distribution_mean_correlation": dist_mean_corr, "mean_variance_trend_correlation": trend_corr,
        "zero_fraction_mean_abs_diff": zero_diff,
        "library_size": {"real": [float(lib_r.min()), float(np.median(lib_r)), float(lib_r.max())],
                         "puppet": [float(lib_p.min()), float(np.median(lib_p)), float(lib_p.max())]},
        "sample_correlation": {"real": corr_mean(er), "puppet": corr_mean(ep)},
        "points": {"mean_real": mean_r[pick].tolist(), "mean_puppet": mean_p[pick].tolist(),
                   "var_real": var_r[pick].tolist(), "var_puppet": var_p[pick].tolist(),
                   "zero_real": zero_r[pick].tolist(), "zero_puppet": zero_p[pick].tolist()},
        "pca": pca,
    }


def build_matrix_report(real_df, puppet_df, config: PuppetConfig, secret_key: bytes) -> dict:
    real, puppet = extract(real_df, config), extract(puppet_df, config, puppet=True)
    return report_from_matrices(real, puppet, config)


MAX_REPORT_CELLS = 3000
MAX_REPORT_GENES = 5000


def _report_matrix(data, groups: np.ndarray, rng: np.random.Generator, genes=None, cells=None) -> tuple[Matrix, np.ndarray, np.ndarray]:
    """An OmicsData as a dense Matrix for the report, subsampled for big single-cell data."""
    n, k = data.shape
    if cells is None:
        cells = np.sort(rng.choice(n, MAX_REPORT_CELLS, replace=False)) if n > MAX_REPORT_CELLS else np.arange(n)
    if genes is None:
        if k > MAX_REPORT_GENES:
            x = data.values[cells]
            mean = np.asarray(x.mean(axis=0)).ravel()
            sq = np.asarray((x.multiply(x) if hasattr(x, "multiply") else x ** 2).mean(axis=0)).ravel()
            genes = np.sort(np.argsort(sq - mean ** 2)[::-1][:MAX_REPORT_GENES])
        else:
            genes = np.arange(k)
    sub = data.values[cells][:, genes]
    values = sub.toarray() if hasattr(sub, "toarray") else np.asarray(sub, dtype=float)
    names = [data.samples[i] for i in cells]
    return Matrix(values, names, groups[cells], [str(g) for g in genes]), genes, cells


def build_omics_report(real_data, puppet_data, real_groups: np.ndarray, slots: np.ndarray, config) -> dict:
    """Report for a format-native omics puppet (omics.make_omics_puppet)."""
    rng = np.random.default_rng([config.seed, 7])
    real, genes, _ = _report_matrix(real_data, real_groups, rng)
    puppet, _, _ = _report_matrix(puppet_data, np.asarray(slots, dtype=object), rng, genes=genes)
    report = report_from_matrices(real, puppet, config)
    report["genes"] = int(real_data.shape[1])
    report["rows_real"], report["rows_puppet"] = len(real_data.samples), len(puppet_data.samples)
    if real_data.shape[0] > MAX_REPORT_CELLS or real_data.shape[1] > MAX_REPORT_GENES:
        report["subsampled"] = {"cells": int(min(real_data.shape[0], MAX_REPORT_CELLS)),
                                "genes": int(min(real_data.shape[1], MAX_REPORT_GENES))}
    return report


def report_from_matrices(real: Matrix, puppet: Matrix, config) -> dict:
    rng = np.random.default_rng([config.seed, 7])
    m = config.matrix
    evaluation = matrix_holdout(real, config, rng)
    checks = []
    if "skipped" in evaluation:
        checks.append({"name": "Holdout test", "status": "info", "detail": f"Skipped: {evaluation['skipped']}."})
    else:
        mem = evaluation["memorization"]
        checks.append({"name": "Memorization (samples)", "status": mem["status"],
                       "detail": f"{mem['closer_to_train_share']:.0%} of puppet samples are closer to the samples "
                                 f"the model was fitted on than to held-out samples (50% = no memorization; "
                                 f"{evaluation['splits']} random splits of {evaluation['samples']} samples, "
                                 f"{evaluation['genes_compared']} most variable genes)."
                                 + (" That is high, but with this few samples the splits vary too much to tell it "
                                    "from chance; Shape level is the safe choice." if mem.get("unclear") else
                                    " With under 20 samples this test has little power: treat it as indicative."
                                    if evaluation["samples"] < 20 else "")})
    checks.append({"name": "Sample names pseudonymized", "status": "info",
                   "detail": "Puppet sample k keeps real sample k's group and a pseudonym of its name, so it joins "
                             "with a pseudonymized metadata table. Its values are drawn from the model."})
    if config.fidelity == "shape":
        checks.append({"name": "Gene identities decoupled", "status": "info",
                       "detail": "Shape level: each gene carries another gene's fitted parameters, so distributions "
                                 "and group effects look real but no gene's values follow the real samples."})
    if effective_rank(config):
        checks.append({"name": "Gene-gene correlation", "status": "info",
                       "detail": f"Factor model of rank {effective_rank(config)}: more structure, more risk. "
                                 "Check memorization above."})
    worst = max((c["status"] for c in checks), key=STATUS_ORDER.get)
    label = {"critical": "high risk", "warning": "review", "good": "low risk", "info": "low risk"}[worst]
    fid = matrix_fidelity(real, puppet, m["model"] == "negative_binomial", rng, config.fidelity)
    return {"kind": "matrix", "fidelity_level": config.fidelity, "model": m["model"], "rank": effective_rank(config),
            "rows_real": len(real.sample_names), "rows_puppet": len(puppet.sample_names),
            "genes": int(real.values.shape[1]), "groups": sorted({str(g) for g in real.groups}),
            "privacy": {"status": "good" if worst == "info" else worst, "label": label, "checks": checks,
                        "evaluation": evaluation},
            "fidelity": fid}


def matrix_summary_text(report: dict) -> str:
    p, f = report["privacy"], report["fidelity"]
    lines = [f"Privacy: {SYMBOL[p['status']]} {p['label'].upper()}"]
    lines += [f"  {SYMBOL[c['status']]} {c['name']}: {c['detail']}" for c in p["checks"]]
    if f["level"] == "shape":
        detail = (f"distribution of gene means r={f['distribution_mean_correlation']:.2f}, mean-variance trend "
                  f"r={f['mean_variance_trend_correlation']:.2f}; genes decoupled by design")
    else:
        detail = (f"gene means r={f['gene_mean_correlation']:.2f}, variances r={f['gene_variance_correlation']:.2f}, "
                  f"zero fractions off by {f['zero_fraction_mean_abs_diff']:.3f}")
    lines.append(f"Fidelity: {SYMBOL[f['status']]} {FIDELITY_LABEL[f['status']]} ({detail})")
    return "\n".join(lines)


# --- HTML --------------------------------------------------------------------

def _xy(series, xlabel: str, ylabel: str, diagonal: bool = False, w: int = 420, h: int = 300) -> str:
    """Scatter of one or more (label, color, xs, ys) series on shared axes."""
    xs_all = np.concatenate([np.asarray(s[2], float) for s in series])
    ys_all = np.concatenate([np.asarray(s[3], float) for s in series])
    lo_x, hi_x = float(np.nanmin(xs_all)), float(np.nanmax(xs_all))
    lo_y, hi_y = float(np.nanmin(ys_all)), float(np.nanmax(ys_all))
    if diagonal:
        lo_x = lo_y = min(lo_x, lo_y)
        hi_x = hi_y = max(hi_x, hi_y)
    pad_l, pad_b, pad = 44, 34, 10
    sx = lambda v: pad_l + (v - lo_x) / ((hi_x - lo_x) or 1) * (w - pad_l - pad)  # noqa: E731
    sy = lambda v: h - pad_b - (v - lo_y) / ((hi_y - lo_y) or 1) * (h - pad_b - pad)  # noqa: E731
    parts = [f'<line x1="{pad_l}" y1="{h - pad_b}" x2="{w - pad}" y2="{h - pad_b}" stroke="var(--axis)"/>',
             f'<line x1="{pad_l}" y1="{pad}" x2="{pad_l}" y2="{h - pad_b}" stroke="var(--axis)"/>']
    for v in np.linspace(lo_x, hi_x, 5):
        parts.append(f'<text x="{sx(v):.1f}" y="{h - pad_b + 14}" text-anchor="middle">{v:.3g}</text>')
    for v in np.linspace(lo_y, hi_y, 5):
        parts.append(f'<text x="{pad_l - 6}" y="{sy(v) + 3:.1f}" text-anchor="end">{v:.3g}</text>')
    parts.append(f'<text x="{(pad_l + w - pad) / 2}" y="{h - 4}" text-anchor="middle">{_e(xlabel)}</text>')
    parts.append(f'<text transform="translate(11,{(h - pad_b) / 2}) rotate(-90)" text-anchor="middle">{_e(ylabel)}</text>')
    if diagonal:
        parts.append(f'<line x1="{sx(lo_x):.1f}" y1="{sy(lo_y):.1f}" x2="{sx(hi_x):.1f}" y2="{sy(hi_y):.1f}" '
                     'stroke="var(--grid)" stroke-width="1.5"/>')
    for label, color, xs, ys in series:
        dots = "".join(f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="2.2"/>' for x, y in zip(xs, ys))
        parts.append(f'<g fill="{color}" fill-opacity="0.45"><title>{_e(label)}</title>{dots}</g>')
    return f'<svg viewBox="0 0 {w} {h}" style="max-width:{w}px" role="img" aria-label="{_e(ylabel)} vs {_e(xlabel)}">{"".join(parts)}</svg>'


def render_matrix_html(report: dict, title: str) -> str:
    p, f = report["privacy"], report["fidelity"]
    pts = f["points"]
    lib = f["library_size"]
    tiles = [
        ("Privacy", p["status"], p["label"].capitalize(), "Measured on samples"),
        ("Fidelity", f["status"], FIDELITY_LABEL[f["status"]].capitalize(),
         f"Gene means r = {f['gene_mean_correlation']:.2f}"),
        ("Zero fractions", "info", f"Δ {f['zero_fraction_mean_abs_diff']:.3f}", "Mean absolute difference per gene"),
    ]
    tiles_html = "".join(
        f'<div class="tile"><div class="label">{_e(a)}</div><div class="value">{_badge(s)}{_e(v)}</div>'
        f'<div class="note">{_e(n)}</div></div>' for a, s, v, n in tiles)
    checks_html = "".join(
        f'<li>{_badge(c["status"])}<div><b>{_e(c["name"])}</b><span class="d">{_e(c["detail"])}</span></div></li>'
        for c in p["checks"])
    legend = ('<div class="legend"><span><i style="background:var(--s1)"></i>Real</span>'
              '<span><i style="background:var(--s2)"></i>Puppet</span></div>')
    pca_r, pca_p = np.array(f["pca"]["real"]), np.array(f["pca"]["puppet"])
    charts = [
        ("Gene means", "Mean log-CPM per gene, real vs puppet. Points on the diagonal match.",
         _xy([("genes", "var(--s1)", pts["mean_real"], pts["mean_puppet"])], "real", "puppet", diagonal=True)),
        ("Mean–variance", "Each gene's variance against its mean, real and puppet overlaid.",
         legend + _xy([("real", "var(--s1)", pts["mean_real"], pts["var_real"]),
                       ("puppet", "var(--s2)", pts["mean_puppet"], pts["var_puppet"])], "mean log-CPM", "variance")),
        ("Zero fractions", "Share of samples with a zero count, per gene.",
         _xy([("genes", "var(--s1)", pts["zero_real"], pts["zero_puppet"])], "real", "puppet", diagonal=True)),
        ("Samples (PCA)", "Real samples on the real data's first two principal components; puppet samples "
         + ("on their own (genes are decoupled at shape level)." if f["pca"].get("own_axes") else "on the same axes."),
         legend + _xy([("real", "var(--s1)", pca_r[:, 0], pca_r[:, 1]),
                       ("puppet", "var(--s2)", pca_p[:, 0], pca_p[:, 1])], "PC1", "PC2")),
    ]
    charts_html = "".join(f'<div class="chart"><h3>{_e(t)}</h3><p class="note">{_e(n)}</p>{svg}</div>' for t, n, svg in charts)
    groups = ", ".join(report["groups"])
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Puppet report</title><style>{CSS}
.grid.wide {{ grid-template-columns: repeat(auto-fill, minmax(380px, 1fr)); }}
</style></head>
<body><main>
<h1>Puppet report</h1>
<p class="sub">{_e(title)} · omics engine ({_e(report['model'].replace('_', ' '))}, factor rank {report['rank']}) ·
{report['rows_real']} real samples → {report['rows_puppet']} puppet samples · {report['genes']:,} genes · groups: {_e(groups)}</p>
<div class="warn-banner">This report summarizes the real data. Keep it local, like the key and mapping files; share only the puppet.</div>
<div class="tiles">{tiles_html}</div>
<h2>Privacy</h2>
<ul class="checks">{checks_html}</ul>
<h2>Fidelity</h2>
<div class="card"><table><thead><tr><th>Measure</th><th class="n">Real</th><th class="n">Puppet</th></tr></thead><tbody>
<tr><td>Library size, min / median / max</td><td class="n">{lib['real'][0]:,.0f} / {lib['real'][1]:,.0f} / {lib['real'][2]:,.0f}</td>
<td class="n">{lib['puppet'][0]:,.0f} / {lib['puppet'][1]:,.0f} / {lib['puppet'][2]:,.0f}</td></tr>
<tr><td>Mean sample–sample correlation</td><td class="n">{f['sample_correlation']['real']:.3f}</td><td class="n">{f['sample_correlation']['puppet']:.3f}</td></tr>
<tr><td>Distribution of gene means (sorted), correlation</td><td class="n" colspan="2">{f['distribution_mean_correlation']:.3f}</td></tr>
<tr><td>Mean\u2013variance trend, correlation</td><td class="n" colspan="2">{f['mean_variance_trend_correlation']:.3f}</td></tr>
<tr><td>Gene means gene by gene, correlation{' (decoupled at shape)' if f['level'] == 'shape' else ''}</td><td class="n" colspan="2">{f['gene_mean_correlation']:.3f}</td></tr>
<tr><td>Gene variances, correlation real vs puppet</td><td class="n" colspan="2">{f['gene_variance_correlation']:.3f}</td></tr>
</tbody></table></div>
<div class="grid wide" style="margin-top:12px">{charts_html}</div>
</main></body></html>
"""
