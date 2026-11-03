"""Engine for omics matrices (genes x samples or samples x genes).

The table engine treats each row as a record. In an expression matrix the
record that needs protecting is the *sample*, and there are few of them
(tens) next to thousands of genes. An empirical per-gene distribution then
remembers every sample (measured: 0.73 memorization on 60 training samples).

This engine models samples instead, with few parameters per gene:

- counts: a negative binomial per gene, with a mean per sample group and a
  dispersion shrunk towards the mean-dispersion trend (as DESeq2/edgeR do),
  and a library size per sample drawn from a fitted log-normal;
- normalized/log values: a normal per gene, with a mean per group and a
  standard deviation shrunk towards the mean-sd trend;
- optional gene-gene correlation through a low-rank factor model on the
  residuals (`rank`, default 0: none; see the report before raising it).

Puppet sample k stands in for real sample k: it keeps that sample's group
and a pseudonymized name (so it still joins with a pseudonymized metadata
table), but its values are drawn from the model, not derived from the sample.
Gene identifiers and gene annotations (length, chromosome) are kept: they
describe the genome, not the people.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.special import ndtr
from scipy.stats import nbinom

from .config import ColumnSpec, PuppetConfig
from .infer import name_tokens, parse_numeric_block
from .models import int_series, parse_values
from .pseudonym import Pseudonymizer, fresh_ids

ANNOTATION_HINTS = {
    "length", "chr", "chrom", "chromosome", "start", "end", "strand", "gene", "genes", "symbol",
    "biotype", "description", "entrez", "ensembl", "geneid", "name", "id", "type", "source", "hgnc",
}
NUMERIC = ("count", "integer", "continuous")
SHRINK_PRIOR_DF = 10  # how strongly per-gene dispersion/sd is pulled towards the trend


def plan_matrix(df: pd.DataFrame, specs: list[ColumnSpec], layout: dict) -> dict | None:
    """The `matrix` section of a config for a detected omics matrix, or None.

    Roles come from the data: a column whose values are all numbers is part of the
    matrix (a lowly expressed gene with counts 0-4 can look categorical), unless it
    is an identifier or, for genes x samples files, a named gene annotation.
    """
    if layout.get("kind") != "matrix":
        return None
    sample = df.head(2000)
    _, bad, _ = parse_numeric_block(sample, [s.name for s in specs], with_decimals=False)
    all_numeric = {s.name: bad[j] == 0 and sample[s.name].notna().any() for j, s in enumerate(specs)}
    if layout["features_axis"] == "rows":  # genes x samples: annotation columns + one column per sample
        annotations = [s.name for s in specs if not all_numeric[s.name] or s.type in ("id", "gene_id")
                       or name_tokens(s.name) & ANNOTATION_HINTS]
        group_column = None
    else:  # samples x genes: sample ID / metadata columns + one column per gene
        annotations = [s.name for s in specs if not all_numeric[s.name] or s.type == "id"]
        groups = [s.name for s in specs if s.name in annotations and s.type == "categorical"]
        group_column = groups[0] if groups else None
    values = [s for s in specs if s.name not in set(annotations)]
    if len(values) < 3:
        return None
    sample_values, _, decimals = parse_numeric_block(sample, [s.name for s in values])
    counts = bool((decimals == 0).all() and np.nanmin(sample_values) >= 0)
    return {
        "engine": "omics",
        "features_axis": layout["features_axis"],
        "annotation_columns": annotations,
        "model": "negative_binomial" if counts else "normal",
        "rank": 0,
        "group_column": group_column,
        "groups": {},
        "samples_out": None,
    }


# --- matrix extraction -------------------------------------------------------

@dataclass
class Matrix:
    values: np.ndarray          # samples x genes
    sample_names: list[str]
    groups: np.ndarray          # group label per sample
    genes: list[str]            # gene column names (samples x genes) or row labels


def extract(df: pd.DataFrame, config: PuppetConfig, puppet: bool = False) -> Matrix:
    m = config.matrix
    annotations = [_out(config, c) if puppet else c for c in m["annotation_columns"]]
    value_cols = [c for c in df.columns if c not in set(annotations)]
    x, _, _ = parse_numeric_block(df, value_cols, with_decimals=False)
    if m["features_axis"] == "rows":
        values, names = x.T, list(value_cols)
        labels = m.get("groups") or {}
        groups = np.array([labels.get(n, "all") for n in names], dtype=object)
        genes = [str(i) for i in range(len(df))]
    else:
        values = x
        id_col = _sample_id_column(config, puppet)
        names = (df[id_col].astype(str).tolist() if id_col else [str(i) for i in range(len(df))])
        group_col = m.get("group_column")
        if group_col and puppet:
            group_col = _out(config, group_col)
        groups = (df[group_col].astype(object).fillna("NA").to_numpy() if group_col and group_col in df
                  else np.full(len(df), "all", dtype=object))
        genes = list(value_cols)
    return Matrix(values, names, groups, genes)


def _out(config: PuppetConfig, name: str) -> str:
    return config.column(name).output_name


def _sample_id_column(config: PuppetConfig, puppet: bool) -> str | None:
    for name in config.matrix["annotation_columns"]:
        spec = config.column(name)
        if spec.type == "id":
            return spec.output_name if puppet else spec.name
    return None


# --- models ------------------------------------------------------------------

def _trend(log_mean: np.ndarray, log_value: np.ndarray) -> np.ndarray:
    """Median of log_value in 20 quantile bins of log_mean, interpolated per gene."""
    ok = np.isfinite(log_mean) & np.isfinite(log_value)
    if ok.sum() < 40:
        return np.full_like(log_mean, np.nanmedian(log_value[ok]) if ok.any() else 0.0)
    edges = np.quantile(log_mean[ok], np.linspace(0, 1, 21))
    centers, medians = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = ok & (log_mean >= lo) & (log_mean <= hi)
        if sel.sum() >= 5:
            centers.append(np.median(log_mean[sel]))
            medians.append(np.median(log_value[sel]))
    if len(centers) < 2:  # too few genes, or all alike: a flat trend
        return np.full_like(log_mean, np.median(log_value[ok]))
    return np.interp(log_mean, centers, medians)


MODELS = ("negative_binomial", "normal", "beta")
# Below this many samples, gene-specific parameters identify them (GSE1297: 31 samples,
# 0.68 memorization at marginals), so the default level is shape.
SHAPE_BELOW = 100
BETA_EPS = 1e-3
CHUNK_CELLS = 20_000_000  # cells (samples x genes) generated at once


class MatrixModel:
    """Fitted per-gene parameters for one matrix; `sample` draws new samples.

    `values` may be dense or scipy sparse (single-cell counts): the negative
    binomial fit then uses sparse sums, and sampling works in chunks."""

    def __init__(self, values, groups: np.ndarray, kind: str, rank: int, rng: np.random.Generator):
        self.kind = kind
        self.notes: list[str] = []
        self.levels, g = np.unique(groups.astype(str), return_inverse=True)
        n, k = values.shape
        n_g = np.bincount(g, minlength=len(self.levels)).astype(float)
        self.group_shares = n_g / n
        df_resid = max(n - len(self.levels), 1)
        w = df_resid / (df_resid + SHRINK_PRIOR_DF)
        indicator = sp.csr_matrix((np.ones(n), (g, np.arange(n))), shape=(len(self.levels), n))
        sparse = sp.issparse(values)
        if sparse and rank and n * k > 50_000_000:
            self.notes.append("factor model skipped: matrix too large to hold densely")
            rank = 0

        if kind == "negative_binomial":
            x = sp.csr_matrix(values) if sparse else np.where(np.isnan(values), 0.0, values)
            libsize = np.maximum(np.asarray(x.sum(axis=1)).ravel(), 1.0)
            self.geo = float(np.exp(np.mean(np.log(libsize))))
            s = libsize / self.geo
            self.log_lib = (float(np.mean(np.log(libsize))), float(np.std(np.log(libsize), ddof=1)) if n > 1 else 0.0)
            y = sp.diags(1 / s) @ x if sparse else x / s[:, None]
            self.mu = np.asarray((indicator @ y).todense() if sparse else indicator @ y) / n_g[:, None]
            sumsq = np.asarray(y.multiply(y).sum(axis=0)).ravel() if sparse else (y ** 2).sum(axis=0)
            var = np.maximum(sumsq - (n_g[:, None] * self.mu ** 2).sum(axis=0), 0) / df_resid
            mbar = (n_g[:, None] * self.mu).sum(axis=0) / n
            with np.errstate(all="ignore"):
                phi = (var - mbar * np.mean(1 / s)) / mbar ** 2
            phi = np.clip(np.nan_to_num(phi, nan=1e-4), 1e-4, 100.0)
            log_mean = np.log(np.where(mbar > 0, mbar, np.nan))
            self.phi = np.exp(w * np.log(phi) + (1 - w) * _trend(log_mean, np.log(phi)))
            self.phi[mbar == 0] = 1e-4
            if rank:
                yd = y.toarray() if sparse else y
                resid = yd - self.mu[g]
                scale = np.sqrt(self.mu[g] / s[:, None] + self.phi * self.mu[g] ** 2)
        else:
            x = values.toarray() if sparse else np.array(values, dtype=float)
            if kind == "beta":  # 0-1 values (methylation): a normal model on the logit scale
                x = np.clip(x, BETA_EPS, 1 - BETA_EPS)
                x = np.log(x / (1 - x))
            x = np.where(np.isnan(x), np.nanmean(x, axis=0), x)
            x = np.nan_to_num(x)
            self.mu = (indicator @ x) / n_g[:, None]
            resid = x - self.mu[g]
            sd = np.sqrt((resid ** 2).sum(axis=0) / df_resid)
            log_sd = np.log(np.where(sd > 0, sd, np.nan))
            trend = _trend(self.mu[g].mean(axis=0), log_sd)
            self.sd = np.where(sd > 0, np.exp(w * np.nan_to_num(log_sd, nan=trend) + (1 - w) * trend), 0.0)
            scale = np.broadcast_to(self.sd, x.shape)

        self.loadings = np.zeros((k, 0))
        self.psi = np.ones(k)
        rank = max(0, min(rank, n // 4, k))
        if rank:
            with np.errstate(all="ignore"):
                z = np.where(scale > 0, resid / scale, 0.0)
            z = (z - z.mean(axis=0)) / np.where(z.std(axis=0) > 0, z.std(axis=0), 1.0)
            _, sv, vt = np.linalg.svd(z, full_matrices=False)
            loadings = vt[:rank].T * (sv[:rank] / np.sqrt(n))
            common = (loadings ** 2).sum(axis=1)
            loadings *= np.sqrt(np.minimum(1.0, 0.95 / np.maximum(common, 1e-12)))[:, None]
            self.loadings, self.psi = loadings, 1.0 - (loadings ** 2).sum(axis=1)

    def shuffle_genes(self, rng: np.random.Generator) -> None:
        """Shape level: hand each gene another gene's parameters (mean per group,
        dispersion or sd, loadings). Distributions, the mean-variance trend and the
        size of group effects survive; gene-specific values, which is what lets a
        handful of samples be recognized, don't."""
        perm = rng.permutation(self.mu.shape[1])
        self.mu = self.mu[:, perm]
        for name in ("phi", "sd", "psi"):
            if hasattr(self, name):
                setattr(self, name, getattr(self, name)[perm])
        self.loadings = self.loadings[perm]

    def sample(self, groups: np.ndarray, rng: np.random.Generator, sparse_out: bool = False):
        """New samples for the given group labels, generated in chunks; sparse if asked."""
        g = np.searchsorted(self.levels, groups.astype(str))
        g = np.where(self.levels[np.minimum(g, len(self.levels) - 1)] == groups.astype(str), g, 0)
        n, k = len(groups), self.mu.shape[1]
        chunk = max(1, CHUNK_CELLS // max(k, 1))
        parts = []
        for start in range(0, n, chunk):
            part = self._sample_chunk(g[start:start + chunk], rng)
            parts.append(sp.csr_matrix(part) if sparse_out else part)
        if not parts:
            return sp.csr_matrix((0, k)) if sparse_out else np.zeros((0, k))
        return sp.vstack(parts, format="csr") if sparse_out else np.vstack(parts)

    def _sample_chunk(self, g: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        n, k = len(g), self.mu.shape[1]
        z = rng.standard_normal((n, k)) * np.sqrt(self.psi)
        if self.loadings.shape[1]:
            z += rng.standard_normal((n, self.loadings.shape[1])) @ self.loadings.T
        if self.kind == "negative_binomial":
            mu_log, sd_log = self.log_lib
            s = np.exp(rng.normal(mu_log, sd_log, n)) / self.geo
            out = np.zeros((n, k))
            live = np.flatnonzero(self.mu[g].max(axis=0) > 0)  # genes never seen expressed stay 0
            mean = s[:, None] * self.mu[g][:, live]
            size = 1.0 / self.phi[live]
            if self.loadings.shape[1]:  # correlated: through the quantile function
                u = np.clip(ndtr(z[:, live]), 1e-12, 1 - 1e-12)
                out[:, live] = nbinom.ppf(u, size, size / (size + mean))
            else:  # independent genes: draw the gamma-Poisson mixture directly (same law, much faster)
                rate = rng.gamma(np.broadcast_to(size, mean.shape), mean / size)
                out[:, live] = rng.poisson(rate)
            return out
        values = self.mu[g] + self.sd * z
        return 1 / (1 + np.exp(-values)) if self.kind == "beta" else values


def effective_rank(config: PuppetConfig) -> int:
    """Factor rank: the configured one, or 2 at "joint" if none was set."""
    rank = config.matrix.get("rank") or 0
    return rank if rank or config.fidelity != "joint" else 2


def fit_model(mat: Matrix, config, rng: np.random.Generator) -> MatrixModel:
    """Fit the matrix model at the config's fidelity:
    shape     - gene parameters shuffled across genes (default under 30 samples);
    marginals - gene-specific parameters;
    joint     - gene-specific parameters plus a factor model (rank 2 unless set)."""
    model = MatrixModel(mat.values, mat.groups, config.matrix["model"], effective_rank(config), rng)
    if config.fidelity == "shape":
        model.shuffle_genes(rng)
    return model


def group_slots(real_groups: np.ndarray, n_out: int, shares: np.ndarray, levels: np.ndarray,
                rng: np.random.Generator) -> np.ndarray:
    """Groups of the puppet samples: real sample k's group for slot k, then by proportion."""
    slots = list(real_groups[: min(n_out, len(real_groups))])
    if n_out > len(slots):
        slots += list(rng.choice(levels, n_out - len(slots), p=shares))
    return np.array(slots, dtype=object)


# --- engine ------------------------------------------------------------------

@dataclass
class Simulation:
    values: object        # samples x genes, dense or sparse
    names: list[str]      # pseudonymized sample names (fresh ones past the real count)
    slots: np.ndarray     # group label of each puppet sample
    model: MatrixModel
    warnings: list[str]


def rank_for(settings: dict, level: str) -> int:
    rank = settings.get("rank") or 0
    return rank if rank or level != "joint" else 2


def small_group_warning(groups: np.ndarray, level: str) -> list[str]:
    small = {str(g): int(c) for g, c in zip(*np.unique(groups.astype(str), return_counts=True)) if c < 5}
    if small and len(np.unique(groups)) > 1 and level != "shape":  # shape decouples genes: safe
        return [f"groups with fewer than 5 samples ({', '.join(f'{g}: {c}' for g, c in small.items())}): a group's "
                "mean profile over thousands of genes is close to its few samples, which makes them identifiable "
                "(Homer et al. 2008). Use the shape level, merge groups, or check the report's memorization."]
    return []


def simulate(values, sample_names: list[str], groups: np.ndarray, settings: dict, level: str, seed: int,
             secret_key: bytes, sparse_out: bool = False) -> Simulation:
    """Fit the per-gene model at `level` and draw puppet samples, one per real sample
    (or `samples_out`), each in its real counterpart's group, with pseudonymized names."""
    from .engine import column_rng

    rng = column_rng(seed, "__omics__")
    warnings = small_group_warning(groups, level)
    model = MatrixModel(values, groups, settings["model"], rank_for(settings, level), rng)
    if level == "shape":
        model.shuffle_genes(rng)
    n_out = settings.get("samples_out") or len(sample_names)
    slots = group_slots(groups, n_out, model.group_shares, model.levels, rng)
    out = model.sample(slots, rng, sparse_out=sparse_out)
    real = [str(x) for x in sample_names[: min(n_out, len(sample_names))]]
    names = [str(x) for x in Pseudonymizer(secret_key).fake_many(real)] if real else []
    override = settings.get("sample_names") or {}  # set by bundles, to keep joins with linked tables
    names = [override.get(r, n) for r, n in zip(real, names)]
    if n_out > len(names):
        names += [str(x) for x in fresh_ids(sample_names, n_out - len(names), rng)]
    return Simulation(out, names, slots, model, warnings + model.notes)


def make_matrix_puppet(df: pd.DataFrame, config: PuppetConfig, secret_key: bytes):
    from .engine import PuppetResult, make_puppet

    m = config.matrix
    warnings: list[str] = []
    mat = extract(df, config)
    if np.isnan(mat.values).any():
        warnings.append(f"{int(np.isnan(mat.values).sum())} missing matrix values were treated as "
                        + ("0" if m["model"] == "negative_binomial" else "the gene mean"))
    sim = simulate(mat.values, mat.sample_names, mat.groups, m, config.fidelity, config.seed, secret_key)
    warnings += sim.warnings
    values, names, slots, model = sim.values, sim.names, sim.slots, sim.model
    n_out = len(names)

    value_specs = [s for s in config.columns if s.name not in set(m["annotation_columns"])]
    counts = m["model"] == "negative_binomial"
    decimals = max([s.params.get("decimals", 0) for s in value_specs] + [0])
    mapping = {"columns": {}, "pseudonymized": {}}
    output_specs: dict[str, ColumnSpec] = {}

    def column(v: np.ndarray) -> pd.Series:
        return int_series(np.round(v)) if counts else pd.Series(np.round(v, decimals))

    if m["features_axis"] == "rows":
        out = {}
        for name in m["annotation_columns"]:  # gene IDs and annotations, kept in gene order
            spec = config.column(name)
            if spec.action == "drop":
                continue
            out[spec.output_name] = (parse_values(df[name], spec) if spec.action == "keep"
                                     else df[name]).reset_index(drop=True)
            output_specs[spec.output_name] = spec
        for j, name in enumerate(names):
            out[name] = column(values[j])
        mapping["pseudonymized"]["<sample columns>"] = {"columns": "headers", "namespace": ""}
        puppet = pd.DataFrame(out)
    else:
        meta_specs = [config.column(c) for c in m["annotation_columns"]]
        id_col, group_col = _sample_id_column(config, False), m.get("group_column")
        out = {}
        other = [s for s in meta_specs if s.name not in (id_col, group_col) and s.action != "drop"]
        if other:  # remaining sample metadata goes through the table engine
            sub = PuppetConfig(columns=other, fidelity="marginals", seed=config.seed, n_rows=n_out,
                               rare_category_threshold=config.rare_category_threshold)
            meta = make_puppet(df[[s.name for s in other]], sub, secret_key)
            warnings += meta.warnings
            output_specs.update(meta.output_specs)
        for spec in meta_specs:
            if spec.action == "drop":
                continue
            if spec.name == id_col:
                out[spec.output_name] = pd.Series(names, dtype=object)
                mapping["pseudonymized"][spec.output_name] = {"column": spec.name, "namespace": ""}
            elif spec.name == group_col:
                out[spec.output_name] = pd.Series(slots, dtype=object)
            else:
                out[spec.output_name] = meta.puppet[spec.output_name]
            output_specs[spec.output_name] = spec
        block = pd.DataFrame({name: column(values[:, j]) for j, name in enumerate(mat.genes)})
        puppet = pd.concat([pd.DataFrame(out), block], axis=1)
    for spec in config.columns:
        if spec.output_name != spec.name and spec.output_name in puppet:
            mapping["columns"][spec.output_name] = spec.name
    info = {"rows": len(puppet), "fidelity": "omics", "omics": {
        "model": m["model"], "samples": len(mat.sample_names), "genes": mat.values.shape[1],
        "groups": [str(x) for x in model.levels], "rank": int(model.loadings.shape[1]),
        "level": config.fidelity}}
    return PuppetResult(puppet, output_specs, mapping, warnings, info)


# --- format-native omics files (omics_io) -----------------------------------------

def choose_model(data) -> str:
    return "negative_binomial" if data.is_counts() else "beta" if data.is_fraction() else "normal"


def default_omics_config(data, fidelity: str | None = None, seed: int = 0) -> PuppetConfig:
    """Settings for an omics file: the matrix section, plus column specs for its sample table."""
    from .infer import STRING, infer_table

    columns = []
    if data.sample_info is not None and data.sample_info.shape[1]:
        info = data.sample_info.astype(object).where(data.sample_info.notna(), None).astype(STRING)
        columns, _ = infer_table(info, seed=seed)
    groups = [c.name for c in columns if c.type == "categorical"]
    level = fidelity or ("shape" if len(data.samples) < SHAPE_BELOW else "marginals")
    return PuppetConfig(columns=columns, fidelity=level, seed=seed, matrix={
        "engine": "omics", "source": "file", "format": data.fmt, "model": choose_model(data), "rank": 0,
        "groups": {}, "group_column": None, "group_candidates": groups, "samples_out": None,
        "keep_annotations": True, "features_axis": "omics"})


def sample_groups(data, m: dict) -> np.ndarray:
    """Group per sample: from a sample-table column, or the explicit sample -> group map."""
    column = m.get("group_column")
    if column and data.sample_info is not None and column in data.sample_info:
        return data.sample_info[column].astype(object).fillna("NA").astype(str).to_numpy()
    labels = m.get("groups") or {}
    return np.array([str(labels.get(s, "all")) for s in data.samples], dtype=object)


@dataclass
class OmicsResult:
    puppet: object        # OmicsData
    groups: np.ndarray    # real groups (for the report)
    slots: np.ndarray     # group of each puppet sample
    mapping: dict
    warnings: list[str]
    info: dict


def make_omics_puppet(data, config: PuppetConfig, secret_key: bytes) -> OmicsResult:
    from .engine import make_puppet
    from .infer import STRING
    from .io import to_text_frame
    from .omics_io import OmicsData

    m = config.matrix
    if data.shape[1] == 0:
        raise ValueError("this file has no measurements, only sample information; treat it as a table")
    groups = sample_groups(data, m)
    values = data.values
    if not data.sparse and np.isnan(values).any() and m["model"] == "negative_binomial":
        values = np.nan_to_num(values)
    sim = simulate(values, data.samples, groups, m, config.fidelity, config.seed, secret_key, sparse_out=data.sparse)
    warnings = list(sim.warnings)
    n_out = len(sim.names)

    info_out = None
    if data.sample_info is not None and data.sample_info.shape[1]:
        info = data.sample_info.astype(object).where(data.sample_info.notna(), None).astype(STRING)
        specs = config.columns or default_omics_config(data).columns
        sub = PuppetConfig(columns=specs, fidelity="marginals", seed=config.seed, n_rows=n_out,
                           rare_category_threshold=config.rare_category_threshold, shuffle_real_columns=False)
        meta = make_puppet(info, sub, secret_key)
        warnings += meta.warnings
        info_out = to_text_frame(meta.puppet, meta.output_specs).astype(object)
        column = m.get("group_column")
        if column:
            out_name = next((s.output_name for s in specs if s.name == column), column)
            if out_name in info_out:
                info_out[out_name] = list(sim.slots)  # each puppet sample keeps its group
    features = data.features if m.get("keep_annotations", True) else data.features[["id"]]
    puppet = OmicsData(sim.values, sim.names, features.copy(), info_out, data.fmt, dict(data.meta))
    mapping = {"columns": {}, "pseudonymized": {"<sample names>": {"namespace": ""}}}
    info = {"rows": n_out, "fidelity": config.fidelity, "omics": {
        "model": m["model"], "samples": len(data.samples), "genes": data.shape[1], "sparse": data.sparse,
        "groups": [str(x) for x in sim.model.levels], "rank": int(sim.model.loadings.shape[1]), "level": config.fidelity}}
    return OmicsResult(puppet, groups, sim.slots, mapping, warnings, info)
