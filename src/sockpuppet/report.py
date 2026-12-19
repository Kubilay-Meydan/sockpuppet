"""The puppet report: what the puppet would reveal, and how faithful it is.

Privacy is measured by re-running the same config on half of a sample of the
real rows ("train") and comparing the resulting puppet against train and
against the other half ("holdout"), which the generator never saw. A puppet
that leaks looks more like its training rows than like unseen rows from the
same population; one that doesn't, can't be told apart:

- memorization: share of puppet rows closer to train than to holdout
  (distance to closest record; 0.5 means no memorization);
- exact copies: puppet rows identical to a training row, vs. the rate at which
  holdout rows happen to equal a training row;
- unique-record copies: the same, for training rows that are unique (singling out);
- attribute inference (as in Anonymeter): an attacker who knows all but one
  column of a person guesses the last one from their nearest puppet row.
  Risk = (success on train targets - success on holdout targets) / (1 - holdout success).

Plus configuration checks (real values kept verbatim, rare categories passed
through) and, on the actual puppet, counts of rows that copy a real record.
Fidelity compares the actual puppet with the real data: per-column
distributions, pairwise associations and a PCA overlay.

The report contains summaries of the real data. It stays local, like the
mapping files.
"""

from __future__ import annotations

import html
import math
from dataclasses import replace

import numpy as np
import pandas as pd

from .config import PuppetConfig
from .engine import apply_missing_codes, generalize, make_puppet
from .infer import STRING, to_datetime
from .models import NUMERIC_KINDS, RARE_CATEGORY, parse_block, parse_floats

EVAL_ROWS = 20_000
EVAL_CELLS = 50_000_000
TARGETS = 500
SAMPLE_ROWS = 5_000
MAX_SECRETS = 6
MAX_ASSOC = 30
MAX_CHARTS = 24
MAX_LEVELS = 30
TIE = 1e-9
STATUS_ORDER = {"info": 0, "good": 1, "warning": 2, "critical": 3}


# --- comparable views ---------------------------------------------------------

def _comparable_specs(config: PuppetConfig):
    """Columns whose real and puppet values can be compared directly."""
    out = []
    for spec in config.columns:
        if spec.action == "generalize":
            out.append((spec, "cat"))
        elif spec.action in ("synthesize", "keep") and spec.type in NUMERIC_KINDS:
            out.append((spec, "num"))
        elif spec.action in ("synthesize", "keep") and spec.type == "categorical":
            out.append((spec, "cat"))
    return out


def _real_view(spec, kind: str, s: pd.Series, reference: pd.Series | None = None) -> np.ndarray:
    if spec.action == "generalize":
        return generalize(s, spec, reference).to_numpy(dtype=object)
    if kind == "num":
        x = parse_floats(s, spec)
        return np.round(x, spec.params.get("decimals", 6)) if spec.type == "continuous" else x
    return s.astype(object).where(s.notna(), None).to_numpy(dtype=object)


def _puppet_view(kind: str, col: pd.Series, spec=None) -> np.ndarray:
    if kind == "num":
        if spec is not None and spec.type == "date" and not pd.api.types.is_datetime64_any_dtype(col):
            col = to_datetime(col.astype(object), spec.params.get("date_format"))  # dates kept as written
        if pd.api.types.is_datetime64_any_dtype(col):
            secs = col.to_numpy("datetime64[s]").astype(np.int64).astype(float)
            secs[col.isna().to_numpy()] = np.nan
            return secs
        return col.to_numpy(dtype=float, na_value=np.nan)
    if pd.api.types.is_numeric_dtype(col):  # numerically coded categories, as written in the source
        col = col.astype(STRING)
    return col.astype(object).where(col.notna(), None).to_numpy(dtype=object)


def _views(df: pd.DataFrame, specs, side: str, reference: pd.DataFrame | None = None) -> dict:
    """Comparable values per column. For real data, generalized columns use bin
    edges from `reference` (the data the puppet was made from) when given."""
    out = {}
    if side == "real":  # numeric columns parsed as one block (wide tables have thousands)
        block = [spec for spec, kind in specs if kind == "num" and spec.action != "generalize"]
        values = parse_block(df, block)
        for j, spec in enumerate(block):
            x = values[:, j]
            out[spec.name] = ("num", np.round(x, spec.params.get("decimals", 6)) if spec.type == "continuous" else x)
    for spec, kind in specs:
        if side == "real" and spec.name not in out:
            ref = reference[spec.name] if reference is not None else None
            out[spec.name] = (kind, _real_view(spec, kind, df[spec.name], ref))
        elif side == "puppet":
            out[spec.name] = (kind, _puppet_view(kind, df[spec.output_name], spec))
    return {spec.name: out[spec.name] for spec, _ in specs}


def _row_hashes(views: dict) -> np.ndarray:
    frame = pd.DataFrame({
        name: (np.round(v, 9) if kind == "num" else pd.Series(v, dtype=object))
        for name, (kind, v) in views.items()
    })
    return pd.util.hash_pandas_object(frame, index=False).to_numpy()


def _take(views: dict, idx: np.ndarray) -> dict:
    return {k: (kind, v[idx]) for k, (kind, v) in views.items()}


# --- encoding and nearest neighbours -----------------------------------------

class Encoder:
    """Rows -> features: numbers as their position among the real values (+ a missing
    flag), categories one-hot scaled by 1/sqrt(2). Within the real range a column
    contributes at most distance 1.

    Positions are interpolated between real values and extended linearly past the
    smallest and largest, so a puppet value between two real ones isn't encoded as a copy
    of the lower one, and values far outside the real range are far from every real row
    instead of piling up on the most extreme one (which made spread-out puppets, such
    as differentially private ones, look like copies of it)."""

    def __init__(self, views: dict):
        self.parts = []
        for name, (kind, v) in views.items():
            if kind == "num":
                obs = np.sort(v[~np.isnan(v)])
                values, first, counts = np.unique(obs, return_index=True, return_counts=True)
                ranks = (first + counts / 2) / max(len(obs), 1)  # mid-rank of each distinct value
                self.parts.append((name, kind, (values, ranks), bool(np.isnan(v).any())))
            else:
                counts = pd.Series(v, dtype=object).fillna("\0missing").value_counts()
                self.parts.append((name, kind, list(counts.index[:MAX_LEVELS]), None))

    @property
    def width(self) -> int:
        return sum(2 if kind == "num" else len(levels) + 1 for _, kind, levels, _ in self.parts)

    def cdf(self, name: str, x: np.ndarray) -> np.ndarray:
        return self._position(next(p[2] for p in self.parts if p[0] == name), x)

    @staticmethod
    def _position(ref, x: np.ndarray) -> np.ndarray:
        values, ranks = ref
        x = np.asarray(x, dtype=float)
        if len(values) == 0:
            return np.zeros_like(x)
        if len(values) == 1:
            return np.where(x == values[0], 0.5, np.where(x < values[0], -0.5, 1.5))
        span = values[-1] - values[0]
        inside = np.interp(x, values, ranks)
        return np.where(x < values[0], ranks[0] - (values[0] - x) / span,
                        np.where(x > values[-1], ranks[-1] + (x - values[-1]) / span, inside))

    def transform(self, views: dict) -> tuple[np.ndarray, dict[str, slice]]:
        blocks, slices, at = [], {}, 0
        for name, kind, ref, _ in self.parts:
            v = views[name][1]
            if kind == "num":
                missing = np.isnan(v)
                cdf = np.where(missing, 0.0, self._position(ref, np.nan_to_num(v)))
                block = np.column_stack([cdf, missing.astype(float)])
            else:
                index = {level: i for i, level in enumerate(ref)}
                codes = np.array([index.get("\0missing" if x is None else x, len(ref)) for x in v])
                block = np.zeros((len(v), len(ref) + 1))
                block[np.arange(len(v)), codes] = 1 / math.sqrt(2)
            blocks.append(block)
            slices[name] = slice(at, at + block.shape[1])
            at += block.shape[1]
        return (np.hstack(blocks) if blocks else np.zeros((len(next(iter(views.values()))[1]), 0))), slices


def nearest(a: np.ndarray, b: np.ndarray, chunk: int = 2048) -> tuple[np.ndarray, np.ndarray]:
    """Distance to, and index of, each row of `a`'s nearest row in `b`."""
    b2 = (b ** 2).sum(axis=1)
    dist, idx = np.empty(len(a)), np.empty(len(a), dtype=np.int64)
    for start in range(0, len(a), chunk):
        block = a[start:start + chunk]
        d2 = (block ** 2).sum(axis=1)[:, None] + b2[None, :] - 2 * block @ b.T
        i = d2.argmin(axis=1)
        idx[start:start + chunk] = i
        dist[start:start + chunk] = np.sqrt(np.maximum(d2[np.arange(len(block)), i], 0))
    return dist, idx


# --- privacy -----------------------------------------------------------------

def _excess_status(diff: float, se: float, warn: float, crit: float) -> str:
    z = diff / se if se > 0 else (math.inf if diff > 0 else 0.0)
    if diff > crit and z > 3:
        return "critical"
    if diff > warn and z > 2:
        return "warning"
    return "good"


def _splits_for(m: int) -> int:
    """Repeat the holdout test on small samples: one split is noisy there (measured sd
    0.04 on 768 rows, about 1.5x what the binomial formula alone predicts)."""
    return 5 if m <= 2000 else 3 if m <= 10_000 else 1


def _se(values: list[float], binomial_se: float) -> float:
    """Standard error of a mean over splits: the larger of the averaged binomial error
    and the observed spread between splits."""
    r = len(values)
    spread = float(np.std(values, ddof=1)) if r > 1 else 0.0
    return max(binomial_se, spread) / math.sqrt(r)


def holdout_evaluation(real: pd.DataFrame, config: PuppetConfig, secret_key: bytes, specs,
                       rng: np.random.Generator, eval_rows: int = EVAL_ROWS, splits: int | None = None) -> dict:
    if not specs:
        return {"skipped": "no columns are synthesized, kept or generalized"}
    probe = real.iloc[: min(len(real), 2000)]
    width = Encoder(_views(probe, specs, "real")).width
    m = min(len(real), eval_rows, max(200, EVAL_CELLS // max(width, 1)))
    if m < 20:
        return {"skipped": f"too few rows ({len(real)}) for a holdout test"}
    # Differentially private puppets sit on a few histogram values, so one split swings
    # widely (0.13 to 0.58 measured on SDTM VS): average at least six, and let their
    # spread set the error.
    splits = splits or (max(_splits_for(m), 6) if config.dp else _splits_for(m))
    runs = [_one_split(real, config, secret_key, specs, rng, m) for _ in range(splits)]
    n_p, n_h = runs[0]["n_puppet"], runs[0]["n_holdout"]
    mean = lambda key: float(np.mean([r[key] for r in runs]))  # noqa: E731
    out = {"rows_used": int(m), "train_rows": n_p, "holdout_rows": n_h, "splits": len(runs)}

    closer = mean("closer")
    distinct = max(1.0, min(r["n_distinct"] for r in runs))
    out["memorization"] = {
        "closer_to_train_share": closer,
        "per_split": [r["closer"] for r in runs],
        "distinct_puppet_rows": distinct,
        "status": _excess_status(closer - 0.5, _se([r["closer"] for r in runs], math.sqrt(0.25 / min(n_p, distinct))),
                                 0.05, 0.10),
    }
    for key, (puppet_key, base_key, warn, crit) in {
        "exact_copies": ("copy_rate", "base_rate", 0.01, 0.05),
        "unique_copies": ("unique_rate", "unique_base_rate", 0.005, 0.02),
    }.items():
        pr, br = mean(puppet_key), mean(base_key)
        binom = math.sqrt(max(pr * (1 - pr), 1e-12) / n_p + max(br * (1 - br), 1e-12) / n_h)
        se = _se([r[puppet_key] - r[base_key] for r in runs], binom)
        out[key] = {"puppet_rate": pr, "baseline_rate": br, "status": _excess_status(pr - br, se, warn, crit)}

    columns = []
    by_column: dict[str, list[dict]] = {}  # splits may compare different columns (see _one_split)
    for r in runs:
        for res in r["inference"]:
            by_column.setdefault(res["column"], []).append(res)
    for name, results in by_column.items():
        first = results[0]
        s_tr = float(np.mean([x["success_train"] for x in results]))
        s_ho = float(np.mean([x["success_holdout"] for x in results]))
        n_t = sum(x["targets_train"] for x in results)
        n_c = sum(x["targets_holdout"] for x in results)
        denom = max(1 - s_ho, 1e-9)
        risk = max(0.0, (s_tr - s_ho) / denom)
        se = math.sqrt(s_tr * (1 - s_tr) / n_t + s_ho * (1 - s_ho) / n_c) / denom
        status = "critical" if risk - 2 * se > 0.2 else "warning" if risk - 2 * se > 0.05 else "good"
        columns.append({"column": first["column"], "success_train": s_tr, "success_holdout": s_ho,
                        "risk": risk, "ci": 2 * se, "status": status})
    if columns:
        worst = max(columns, key=lambda r: (STATUS_ORDER[r["status"]], r["risk"]))
        out["inference"] = {"columns": columns, "max_risk": worst["risk"], "status": worst["status"]}
    else:
        out["inference"] = {"skipped": "needs at least two comparable columns", "columns": []}
    return out


def _one_split(real, config, secret_key, specs, rng, m) -> dict:
    rows = rng.choice(len(real), m, replace=False)
    train = real.iloc[np.sort(rows[: m // 2])].reset_index(drop=True)
    hold = real.iloc[np.sort(rows[m // 2:])].reset_index(drop=True)
    eval_config = replace(config, n_rows=len(train))
    puppet = apply_missing_codes(make_puppet(train, eval_config, secret_key).puppet, config, puppet=True)

    v_train = _views(train, specs, "real")
    v_hold = _views(hold, specs, "real", reference=train)
    v_pup = _views(puppet, specs, "puppet")
    # A column with one value in the puppet (all empty, say, under heavy DP noise) says
    # nothing about any row, but it would still decide which real rows are "nearest":
    # whichever half holds more rows with that value wins every puppet row, whatever the
    # puppet saw (measured: a puppet made from the holdout half scored the same). Leave
    # such columns out of the comparison.
    flat = {k for k, (kind, v) in v_pup.items() if _constant(kind, v)}
    if flat:
        v_train, v_hold, v_pup = ({k: x for k, x in v.items() if k not in flat} for v in (v_train, v_hold, v_pup))
    if not v_pup:  # nothing varies: the puppet can't be closer to any row
        return {"n_puppet": len(puppet), "n_holdout": len(hold), "n_distinct": 1.0, "closer": 0.5,
                "copy_rate": 0.0, "base_rate": 0.0, "unique_rate": 0.0, "unique_base_rate": 0.0, "inference": []}
    # Fit the encoding on train and holdout pooled: an encoding fitted on train
    # alone places train rows more evenly than unseen ones, which makes any
    # smooth puppet look closer to train in high dimensions (measured: 0.73 for
    # a puppet that never saw train, vs 0.48 pooled).
    enc = Encoder({k: (kind, np.concatenate([v, v_hold[k][1]])) for k, (kind, v) in v_train.items()})
    x_train, slices = enc.transform(v_train)
    x_hold, _ = enc.transform(v_hold)
    x_pup, _ = enc.transform(v_pup)

    d_tr, _ = nearest(x_pup, x_train)
    d_ho, _ = nearest(x_pup, x_hold)
    d_hold_train, _ = nearest(x_hold, x_train)
    counts = pd.Series(_row_hashes(v_train)).value_counts()
    unique = counts[counts == 1].index.to_numpy()
    return {
        "n_puppet": len(x_pup), "n_holdout": len(x_hold),
        # Identical puppet rows land on the same side together, so a puppet that is mostly
        # a few repeated rows (a very noisy DP puppet: empty columns, RARE_CATEGORY) gives
        # few independent samples: 1 / sum(share^2) of its distinct rows.
        "n_distinct": _effective_rows(x_pup),
        "closer": float((d_tr < d_ho - TIE).mean() + 0.5 * (np.abs(d_tr - d_ho) <= TIE).mean()),
        "copy_rate": float((d_tr <= TIE).mean()), "base_rate": float((d_hold_train <= TIE).mean()),
        "unique_rate": float(np.isin(_row_hashes(v_pup), unique).mean()),
        "unique_base_rate": float(np.isin(_row_hashes(v_hold), unique).mean()),
        "inference": _inference(enc, slices, v_train, v_hold, v_pup, x_train, x_hold, x_pup, rng),
    }


def _constant(kind: str, v: np.ndarray) -> bool:
    if kind == "num":
        x = np.asarray(v, dtype=float)
        return bool(np.isnan(x).all() or (not np.isnan(x).any() and np.nanmin(x) == np.nanmax(x)))
    return pd.Series(v, dtype=object).nunique(dropna=False) <= 1


def _effective_rows(x: np.ndarray) -> float:
    if not len(x):
        return 0.0
    _, counts = np.unique(np.round(x, 9), axis=0, return_counts=True)
    share = counts / counts.sum()
    return float(1 / (share ** 2).sum())


def _inference(enc, slices, v_train, v_hold, v_pup, x_train, x_hold, x_pup, rng) -> list[dict]:
    """Raw success rates of the nearest-record attribute attack, per secret column."""
    names = list(slices)
    if len(names) < 2:
        return []
    # Categorical secrets first (diagnoses, flags), then numeric ones.
    secrets = sorted(names, key=lambda n: v_train[n][0] != "cat")[:MAX_SECRETS]
    t_tr = rng.choice(len(x_train), min(TARGETS, len(x_train)), replace=False)
    t_ho = rng.choice(len(x_hold), min(TARGETS, len(x_hold)), replace=False)
    results = []
    for name in secrets:
        mask = np.ones(x_pup.shape[1], dtype=bool)
        mask[slices[name]] = False
        kind = v_train[name][0]

        def success(x_targets, views_targets, idx_targets):
            _, nn = nearest(x_targets[idx_targets][:, mask], x_pup[:, mask])
            guess, truth = v_pup[name][1][nn], views_targets[name][1][idx_targets]
            if kind == "cat":
                return np.array([g == t for g, t in zip(guess, truth)], dtype=float)
            both_missing = np.isnan(guess) & np.isnan(truth)
            close = np.abs(enc.cdf(name, guess) - enc.cdf(name, truth)) <= 0.05
            return np.where(both_missing, 1.0, np.where(np.isnan(guess) | np.isnan(truth), 0.0, close))

        results.append({"column": name, "success_train": float(success(x_train, v_train, t_tr).mean()),
                        "success_holdout": float(success(x_hold, v_hold, t_ho).mean()),
                        "targets_train": len(t_tr), "targets_holdout": len(t_ho)})
    return results


def configuration_checks(real: pd.DataFrame, config: PuppetConfig) -> list[dict]:
    checks = []
    kept = [s for s in config.columns if s.action == "keep" and s.type not in ("gene_id", "empty")]
    kept_ids = [s.name for s in kept if s.type == "id"]
    if kept_ids:
        checks.append({"name": "Real identifiers kept", "status": "critical",
                       "detail": f"Kept verbatim: {', '.join(kept_ids)}. Pseudonymize or drop them."})
    other = [s.name for s in kept if s.type != "id"]
    if other:
        checks.append({"name": "Real values kept", "status": "warning",
                       "detail": f"Kept verbatim (shuffled per column): {', '.join(other)}."})
    passed = []
    for s in config.columns:
        if s.action in ("keep", "pseudonymize") and s.type == "categorical":
            threshold = s.params.get("rare_threshold", config.rare_category_threshold)
            counts = real[s.name].value_counts()
            n_rare = int((counts < threshold).sum())
            if n_rare:
                passed.append(f"{s.name} ({n_rare})")
    if passed:
        checks.append({"name": "Rare categories passed through", "status": "warning",
                       "detail": "Levels seen in fewer than the rare threshold of rows reach the puppet "
                                 f"via keep/pseudonymize: {', '.join(passed)}. Synthesize to merge them."})
    pseudo = [s.name for s in config.columns if s.action == "pseudonymize"]
    if pseudo:
        checks.append({"name": "Pseudonymized columns", "status": "info",
                       "detail": f"{', '.join(pseudo)}: consistent fakes, so puppets of different tables "
                                 "can be joined, by you and by anyone holding both. Reversible only with "
                                 "your local key."})
    return checks


def puppet_copies(real: pd.DataFrame, puppet: pd.DataFrame, specs) -> dict:
    """On the actual puppet: rows identical to a real record (over comparable columns)."""
    if not specs:
        return {}
    h_real = _row_hashes(_views(real, specs, "real"))
    h_pup = _row_hashes(_views(puppet, specs, "puppet"))
    counts = pd.Series(h_real).value_counts()
    return {
        "rows": len(h_pup),
        "copies": int(np.isin(h_pup, counts.index.to_numpy()).sum()),
        "unique_copies": int(np.isin(h_pup, counts[counts == 1].index.to_numpy()).sum()),
        "columns": len(specs),
    }


# --- fidelity ----------------------------------------------------------------

def _ks(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.sort(a[~np.isnan(a)]), np.sort(b[~np.isnan(b)])
    if len(a) == 0 or len(b) == 0:
        return 1.0 if len(a) != len(b) else 0.0
    grid = np.concatenate([a, b])
    return float(np.max(np.abs(np.searchsorted(a, grid, "right") / len(a) - np.searchsorted(b, grid, "right") / len(b))))


def _shares(v: np.ndarray) -> pd.Series:
    s = pd.Series(v, dtype=object).dropna()
    return s.value_counts(normalize=True) if len(s) else pd.Series(dtype=float)


def _tvd(a: np.ndarray, b: np.ndarray) -> float:
    pa_, pb = _shares(a), _shares(b)
    return float(0.5 * pa_.subtract(pb, fill_value=0).abs().sum())


def _association(x, kind_x, y, kind_y) -> float:
    if kind_x == "num" and kind_y == "num":
        ok = ~np.isnan(x) & ~np.isnan(y)
        if ok.sum() < 3:
            return 0.0
        rx, ry = pd.Series(x[ok]).rank().to_numpy(), pd.Series(y[ok]).rank().to_numpy()
        if rx.std() == 0 or ry.std() == 0:
            return 0.0
        return float(np.corrcoef(rx, ry)[0, 1])
    if kind_x == "cat" and kind_y == "cat":
        table = pd.crosstab(pd.Series(x, dtype=object), pd.Series(y, dtype=object))
        if min(table.shape) < 2:
            return 0.0
        observed = table.to_numpy(float)
        expected = observed.sum(1, keepdims=True) * observed.sum(0, keepdims=True) / observed.sum()
        chi2 = ((observed - expected) ** 2 / expected).sum()
        return float(math.sqrt(chi2 / observed.sum() / (min(table.shape) - 1)))
    num, cat = (x, y) if kind_x == "num" else (y, x)
    ok = ~np.isnan(num) & pd.notna(cat)
    if ok.sum() < 3 or np.nanvar(num[ok]) == 0:
        return 0.0
    frame = pd.DataFrame({"v": num[ok], "g": pd.Series(cat[ok], dtype=object)})
    means = frame.groupby("g")["v"].agg(["mean", "size"])
    between = (means["size"] * (means["mean"] - frame["v"].mean()) ** 2).sum()
    return float(math.sqrt(between / ((frame["v"] - frame["v"].mean()) ** 2).sum()))


def fidelity(real: pd.DataFrame, puppet: pd.DataFrame, specs, config: PuppetConfig,
             rng: np.random.Generator) -> dict:
    if not specs:
        return {"columns": [], "skipped": "no comparable columns"}
    r_rows = np.sort(rng.choice(len(real), min(len(real), SAMPLE_ROWS), replace=False))
    p_rows = np.sort(rng.choice(len(puppet), min(len(puppet), SAMPLE_ROWS), replace=False))
    vr = _views(real.iloc[r_rows], specs, "real", reference=real)
    vp = _views(puppet.iloc[p_rows], specs, "puppet")

    columns = []
    for spec, kind in specs:
        a, b = vr[spec.name][1], vp[spec.name][1]
        miss_a = float(np.mean(np.isnan(a)) if kind == "num" else np.mean([v is None for v in a]))
        miss_b = float(np.mean(np.isnan(b)) if kind == "num" else np.mean([v is None for v in b]))
        stat = _ks(a, b) if kind == "num" else _tvd(a, b)
        columns.append({"column": spec.name, "puppet_column": spec.output_name, "kind": kind,
                        "metric": "KS" if kind == "num" else "TVD", "distance": stat,
                        "similarity": 1 - stat, "missing_real": miss_a, "missing_puppet": miss_b})
    similarity = float(np.mean([c["similarity"] for c in columns]))

    # Associations, for the synthesized columns first.
    chosen = sorted(specs, key=lambda sk: sk[0].action != "synthesize")[:MAX_ASSOC]
    names = [s.name for s, _ in chosen]
    k = len(names)
    real_m, pup_m = np.eye(k), np.eye(k)
    for i in range(k):
        for j in range(i + 1, k):
            (ki, xi), (kj, xj) = vr[names[i]], vr[names[j]]
            real_m[i, j] = real_m[j, i] = _association(xi, ki, xj, kj)
            (ki, xi), (kj, xj) = vp[names[i]], vp[names[j]]
            pup_m[i, j] = pup_m[j, i] = _association(xi, ki, xj, kj)
    off = ~np.eye(k, dtype=bool)
    assoc_diff = float(np.mean(np.abs(pup_m - real_m)[off])) if k > 1 else 0.0

    # PCA overlay on the encoded rows.
    enc = Encoder(vr)
    xr, _ = enc.transform(_take(vr, np.arange(min(1000, len(r_rows)))))
    xp, _ = enc.transform(_take(vp, np.arange(min(1000, len(p_rows)))))
    mean = xr.mean(axis=0)
    pca = None
    if xr.shape[1] >= 2 and len(xr) >= 3:
        _, _, vt = np.linalg.svd(xr - mean, full_matrices=False)
        pca = {"real": ((xr - mean) @ vt[:2].T).tolist(), "puppet": ((xp - mean) @ vt[:2].T).tolist()}

    if similarity >= 0.9:
        col_status = "good"
    elif similarity >= 0.75:
        col_status = "warning"
    else:
        col_status = "critical"
    if config.fidelity != "joint":
        assoc_status = "info"
    elif assoc_diff <= 0.05:
        assoc_status = "good"
    elif assoc_diff <= 0.15:
        assoc_status = "warning"
    else:
        assoc_status = "critical"
    return {
        "columns": columns, "similarity": similarity, "column_status": col_status,
        "associations": {"columns": names, "real": real_m.tolist(), "puppet": pup_m.tolist(),
                         "mean_abs_diff": assoc_diff, "status": assoc_status},
        "pca": pca,
        "charts": _chart_data(specs[:MAX_CHARTS], vr, vp),
    }


def _chart_data(specs, vr, vp) -> list[dict]:
    charts = []
    for spec, kind in specs:
        a, b = vr[spec.name][1], vp[spec.name][1]
        if kind == "num":
            obs = a[~np.isnan(a)]
            if len(obs) == 0:
                continue
            lo, hi = np.quantile(obs, [0.005, 0.995])
            if hi <= lo:
                hi = lo + 1
            if spec.type in ("integer", "count"):  # whole-number bins, so values split evenly
                step = max(1, int(np.ceil((np.ceil(hi) - np.floor(lo) + 1) / 30)))
                edges = np.arange(np.floor(lo) - 0.5, np.ceil(hi) + step, step)
            else:
                edges = np.linspace(lo, hi, 31)
            ra = np.histogram(np.clip(obs, lo, hi), edges)[0] / max(len(obs), 1)
            pb = b[~np.isnan(b)]
            rb = np.histogram(np.clip(pb, lo, hi), edges)[0] / max(len(pb), 1)
            date = spec.type == "date"
            charts.append({"column": spec.name, "kind": "num", "edges": edges.tolist(), "real": ra.tolist(),
                           "puppet": rb.tolist(), "date": date})
        else:
            sa, sb = _shares(a), _shares(b)
            levels = list(sa.index[:6])
            if RARE_CATEGORY in sb.index and RARE_CATEGORY not in levels:
                levels.append(RARE_CATEGORY)
            rest_a = max(0.0, 1 - sa.reindex(levels).fillna(0).sum())
            rest_b = max(0.0, 1 - sb.reindex(levels).fillna(0).sum())
            rows = [{"level": str(level), "real": float(sa.get(level, 0)), "puppet": float(sb.get(level, 0))}
                    for level in levels]
            if rest_a > 0.005 or rest_b > 0.005:
                rows.append({"level": "other", "real": rest_a, "puppet": rest_b})
            charts.append({"column": spec.name, "kind": "cat", "rows": rows})
    return charts


# --- assembly ----------------------------------------------------------------

def build_report(real: pd.DataFrame, puppet: pd.DataFrame, config: PuppetConfig, secret_key: bytes,
                 eval_rows: int = EVAL_ROWS) -> dict:
    if config.matrix and config.matrix.get("engine") == "omics":
        from .omics_report import build_matrix_report

        return build_matrix_report(apply_missing_codes(real, config), puppet, config, secret_key)
    if config.dp:  # judge the columns as they were made: under DP nothing is kept or pseudonymized
        from .dp import prepare, resolve

        config = resolve(config, real)
        config = replace(config, columns=prepare(config, []))
    rng = np.random.default_rng([config.seed, 7])
    real = apply_missing_codes(real, config)
    puppet = apply_missing_codes(puppet, config, puppet=True)
    specs = _comparable_specs(config)
    evaluation = holdout_evaluation(real, config, secret_key, specs, rng, eval_rows)
    checks = configuration_checks(real, config)
    privacy = []
    if "skipped" in evaluation:
        privacy.append({"name": "Holdout test", "status": "info", "detail": f"Skipped: {evaluation['skipped']}."})
    else:
        mem = evaluation["memorization"]
        privacy.append({"name": "Memorization", "status": mem["status"],
                        "detail": f"{mem['closer_to_train_share']:.0%} of puppet rows are closer to the rows "
                                  "they were made from than to unseen rows (50% = no memorization"
                                  + (f"; average of {evaluation['splits']} random splits" if evaluation["splits"] > 1 else "")
                                  + ")."
                                  + (f" Most puppet rows repeat a few patterns (about {mem['distinct_puppet_rows']:.0f} "
                                     "independent ones), so this measure is rough." if mem.get("distinct_puppet_rows", 1e9) < 30 else "")})
        ex = evaluation["exact_copies"]
        common = ex["baseline_rate"] > 0.5  # most rows are shared combinations: a copy is no news
        privacy.append({"name": "Exact copies", "status": "info" if common and ex["status"] != "good" else ex["status"],
                        "detail": f"{ex['puppet_rate']:.1%} of puppet rows equal a source row; unseen real rows "
                                  f"equal one {ex['baseline_rate']:.1%} of the time by chance."
                                  + (" Most rows here are combinations many rows share, so this can't tell copying "
                                     "from chance; the check on one-of-a-kind records below is the one that counts."
                                     if common else "")})
        un = evaluation["unique_copies"]
        privacy.append({"name": "Copies of unique records", "status": un["status"],
                        "detail": f"{un['puppet_rate']:.2%} of puppet rows reproduce a one-of-a-kind source "
                                  f"record (chance level {un['baseline_rate']:.2%})."})
        inf = evaluation["inference"]
        if inf.get("columns"):
            worst = max(inf["columns"], key=lambda r: r["risk"])
            privacy.append({"name": "Attribute inference", "status": inf["status"],
                            "detail": f"Highest risk {worst['risk']:.0%} (±{worst['ci']:.0%}) for "
                                      f"“{worst['column']}”: knowing someone's other columns, the puppet "
                                      "improves a guess of this one by that much over population patterns."})
    privacy += checks
    if config.dp:
        from .dp import settings as dp_settings

        s = dp_settings(config)
        unit = s["unit_label"] or s["unit"]
        who = f"person (each value of {unit}, all their rows together)" if unit else "row"
        privacy.insert(0, {"name": "Differential privacy", "status": "good",
                           "detail": f"ε = {s['epsilon']:g}, δ = {s['delta']:g} per {who}: adding or removing one "
                                     "changes the chance of any puppet by at most a factor e^ε (plus δ). Row count, "
                                     "number of people, column names, types and formats are treated as public."
                                     + (" Above ε = 5 that bound is loose in practice; the measured checks below "
                                        "show how close the puppet gets." if s["epsilon"] > 5 else "")})
    copies = puppet_copies(real, puppet, specs)
    fid = fidelity(real, puppet, specs, config, rng)
    worst = max((c["status"] for c in privacy), key=STATUS_ORDER.get, default="good")
    overall = {"critical": "high risk", "warning": "review", "good": "low risk", "info": "low risk"}[worst]
    return {
        "fidelity_level": config.fidelity, "rows_real": len(real), "rows_puppet": len(puppet),
        "privacy": {"status": "good" if worst == "info" else worst, "label": overall, "checks": privacy,
                    "evaluation": evaluation, "puppet_copies": copies},
        "fidelity": fid,
    }


SYMBOL = {"good": "✓", "warning": "!", "critical": "✕", "info": "i"}
FIDELITY_LABEL = {"good": "faithful", "warning": "approximate", "critical": "rough"}


def summary_text(report: dict) -> str:
    if report.get("kind") == "matrix":
        from .omics_report import matrix_summary_text

        return matrix_summary_text(report)
    p, f = report["privacy"], report["fidelity"]
    lines = [f"Privacy: {SYMBOL[p['status']]} {p['label'].upper()}"]
    lines += [f"  {SYMBOL[c['status']]} {c['name']}: {c['detail']}" for c in p["checks"]]
    if f.get("columns"):
        assoc = f["associations"]
        a_txt = (f"associations off by {assoc['mean_abs_diff']:.2f} on average"
                 if assoc["status"] != "info" else f"associations not kept at “{report['fidelity_level']}” (by design)")
        lines.append(f"Fidelity: {SYMBOL[f['column_status']]} {FIDELITY_LABEL[f['column_status']]} "
                     f"(column similarity {f['similarity']:.2f}; {a_txt})")
    return "\n".join(lines)


# --- HTML --------------------------------------------------------------------

CSS = """
:root {
  color-scheme: light;
  --page: #f9f9f7; --surface: #fcfcfb; --ink: #0b0b0b; --ink-2: #52514e; --muted: #898781;
  --grid: #e1e0d9; --axis: #c3c2b7; --border: rgba(11,11,11,0.10);
  --s1: #2a78d6; --s2: #eb6834;
  --good: #0ca30c; --warning: #fab219; --critical: #d03b3b; --info: #898781;
  --div-neg: #1c5cab; --div-mid: #f0efec; --div-pos: #e34948;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    color-scheme: dark;
    --page: #0d0d0d; --surface: #1a1a19; --ink: #f0efec; --ink-2: #c3c2b7;
    --grid: #2c2c2a; --axis: #383835; --border: rgba(255,255,255,0.10);
    --s1: #3987e5; --s2: #d95926; --div-neg: #3987e5; --div-mid: #383835; --div-pos: #e66767;
  }
}
:root[data-theme="dark"] {
  color-scheme: dark;
  --page: #0d0d0d; --surface: #1a1a19; --ink: #f0efec; --ink-2: #c3c2b7;
  --grid: #2c2c2a; --axis: #383835; --border: rgba(255,255,255,0.10);
  --s1: #3987e5; --s2: #d95926; --div-neg: #3987e5; --div-mid: #383835; --div-pos: #e66767;
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--page); color: var(--ink);
  font: 15px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; }
main { max-width: 1080px; margin: 0 auto; padding: 32px 16px 64px; }
h1 { font-size: 26px; margin: 0 0 4px; }
h2 { font-size: 19px; margin: 40px 0 12px; }
.sub { color: var(--ink-2); margin: 0 0 24px; }
.warn-banner { border: 1px solid var(--border); border-left: 4px solid var(--warning); background: var(--surface);
  padding: 10px 14px; border-radius: 8px; color: var(--ink-2); font-size: 14px; }
.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 12px; margin-top: 20px; }
.tile { background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 16px 18px; }
.tile .label { color: var(--ink-2); font-size: 13px; }
.tile .value { font-size: 24px; font-weight: 600; display: flex; align-items: center; gap: 10px; margin-top: 4px; }
.tile .note { color: var(--ink-2); font-size: 13px; margin-top: 4px; }
.badge { display: inline-grid; place-items: center; width: 22px; height: 22px; border-radius: 50%;
  color: #fff; font-size: 13px; font-weight: 700; flex: none; }
.badge.good { background: var(--good); } .badge.warning { background: var(--warning); color: #0b0b0b; }
.badge.critical { background: var(--critical); } .badge.info { background: var(--info); }
.checks { list-style: none; padding: 0; margin: 0; background: var(--surface); border: 1px solid var(--border);
  border-radius: 12px; }
.checks li { display: flex; gap: 12px; padding: 12px 16px; border-top: 1px solid var(--border); }
.checks li:first-child { border-top: 0; }
.checks b { display: block; font-weight: 600; }
.checks span.d { color: var(--ink-2); font-size: 14px; }
table { border-collapse: collapse; width: 100%; font-size: 13px; font-variant-numeric: tabular-nums; }
th, td { text-align: left; padding: 6px 10px; border-bottom: 1px solid var(--border); }
th { color: var(--ink-2); font-weight: 600; }
td.n, th.n { text-align: right; }
.card { background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 14px 16px; overflow-x: auto; }
.legend { display: flex; gap: 18px; color: var(--ink-2); font-size: 13px; margin: 0 0 10px; }
.legend i { display: inline-block; width: 14px; height: 3px; border-radius: 2px; vertical-align: middle; margin-right: 6px; }
.grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(250px, 1fr)); gap: 12px; }
.chart { background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 10px 12px; }
.chart h3 { font-size: 13px; font-weight: 600; margin: 0 0 6px; overflow-wrap: anywhere; }
.chart svg { display: block; width: 100%; height: auto; }
svg text { fill: var(--muted); font-size: 10px; }
.hit:hover { fill: var(--ink); fill-opacity: 0.06; }
details { margin-top: 12px; }
summary { cursor: pointer; color: var(--ink-2); }
.note { color: var(--ink-2); font-size: 13px; }
"""


def _e(x) -> str:
    return html.escape(str(x))


def _badge(status: str) -> str:
    label = {"good": "OK", "warning": "Review", "critical": "Problem", "info": "Note"}[status]
    return f'<span class="badge {status}" role="img" aria-label="{label}">{SYMBOL[status]}</span>'


def _num_chart(c: dict) -> str:
    w, h, pad = 240, 110, 18
    top = max(max(c["real"]), max(c["puppet"]), 1e-9)
    n = len(c["real"])
    step = w / n

    def line(values):
        pts = []
        for i, v in enumerate(values):
            y = h - pad - (h - 2 * pad) * v / top
            pts += [f"{i * step:.1f},{y:.1f}", f"{(i + 1) * step:.1f},{y:.1f}"]
        return " ".join(pts)

    edges = c["edges"]

    def fmt(v):
        if c.get("date"):
            return str(pd.to_datetime(v, unit="s").date())
        return f"{v:.4g}" if not float(v + 0.5).is_integer() else f"{v + 0.5:.0f}"

    hits = "".join(
        f'<rect class="hit" x="{i * step:.1f}" y="0" width="{step:.1f}" height="{h - pad}" fill="transparent">'
        f'<title>{_e(fmt(edges[i]))} to {_e(fmt(edges[i + 1]))}: real {c["real"][i]:.1%}, puppet {c["puppet"][i]:.1%}</title></rect>'
        for i in range(n))
    return (
        f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="Distribution of {_e(c["column"])}, real vs puppet">'
        f'<line x1="0" x2="{w}" y1="{h - pad}" y2="{h - pad}" stroke="var(--axis)" stroke-width="1"/>'
        f'<polyline points="{line(c["real"])}" fill="none" stroke="var(--s1)" stroke-width="2" stroke-linejoin="round"/>'
        f'<polyline points="{line(c["puppet"])}" fill="none" stroke="var(--s2)" stroke-width="2" stroke-linejoin="round"/>'
        f'{hits}'
        f'<text x="0" y="{h - 4}">{_e(fmt(edges[0]))}</text>'
        f'<text x="{w}" y="{h - 4}" text-anchor="end">{_e(fmt(edges[-1]))}</text></svg>'
    )


def _cat_chart(c: dict) -> str:
    rows = c["rows"]
    label_w, w, bar, gap, row_h = 86, 240, 6, 2, 22
    value_w = 62  # room for the "40% / 41%" label after the longest bar
    h = row_h * len(rows) + 4
    scale = (w - label_w - value_w) / max(max(max(r["real"], r["puppet"]) for r in rows), 1e-9)
    parts = []
    for i, r in enumerate(rows):
        y = i * row_h + 3
        name = r["level"] if len(r["level"]) <= 13 else r["level"][:12] + "…"
        parts.append(f'<text x="0" y="{y + bar + 3}">{_e(name)}</text>')
        for j, (key, color) in enumerate((("real", "var(--s1)"), ("puppet", "var(--s2)"))):
            width = max(r[key] * scale, 0.5)
            parts.append(f'<rect x="{label_w}" y="{y + j * (bar + gap)}" width="{width:.1f}" height="{bar}" '
                         f'rx="2" fill="{color}"/>')
        parts.append(f'<text x="{label_w + max(r["real"], r["puppet"]) * scale + 4:.1f}" y="{y + bar + 3}">'
                     f'{r["real"]:.0%} / {r["puppet"]:.0%}</text>')
        parts.append(f'<rect class="hit" x="0" y="{y - 2}" width="{w}" height="{row_h}" fill="transparent">'
                     f'<title>{_e(r["level"])}: real {r["real"]:.1%}, puppet {r["puppet"]:.1%}</title></rect>')
    return (f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="Category shares of {_e(c["column"])}, '
            f'real vs puppet">{"".join(parts)}</svg>')


def _heatmap(assoc: dict) -> str:
    names, real, pup = assoc["columns"], np.array(assoc["real"]), np.array(assoc["puppet"])
    k = len(names)
    if k < 2:
        return '<p class="note">Needs at least two comparable columns.</p>'
    cell, label = 18, 120
    size = label + cell * k
    parts = []
    for i, name in enumerate(names):
        short = name if len(name) <= 18 else name[:17] + "…"
        parts.append(f'<text x="{label - 6}" y="{label + i * cell + 13}" text-anchor="end">{_e(short)}</text>')
        parts.append(f'<text transform="translate({label + i * cell + 12},{label - 6}) rotate(-60)">{_e(short)}</text>')
        for j in range(k):
            d = pup[i, j] - real[i, j]
            share = min(abs(d) / 0.5, 1.0) * 100
            pole = "var(--div-pos)" if d > 0 else "var(--div-neg)"
            fill = f"color-mix(in oklab, {pole} {share:.0f}%, var(--div-mid))"
            parts.append(
                f'<rect x="{label + j * cell + 1}" y="{label + i * cell + 1}" width="{cell - 2}" height="{cell - 2}" '
                f'rx="2" style="fill:{fill}"><title>{_e(names[i])} × {_e(names[j])}: real {real[i, j]:.2f}, '
                f'puppet {pup[i, j]:.2f} (Δ {d:+.2f})</title></rect>')
    legend = ('<div class="legend"><span><i style="background:var(--div-neg)"></i>weaker in puppet</span>'
              '<span><i style="background:var(--div-mid)"></i>same</span>'
              '<span><i style="background:var(--div-pos)"></i>stronger in puppet</span></div>')
    return (f'{legend}<svg viewBox="0 0 {size} {size}" style="max-width:{size}px" role="img" '
            f'aria-label="Association difference, puppet minus real">{"".join(parts)}</svg>')


def _scatter(pca: dict | None) -> str:
    if not pca:
        return '<p class="note">Not enough columns for a projection.</p>'
    real, pup = np.array(pca["real"]), np.array(pca["puppet"])
    both = np.vstack([real, pup])
    lo, hi = both.min(axis=0), both.max(axis=0)
    span = np.where(hi > lo, hi - lo, 1)
    w, h, pad = 420, 300, 12

    def dots(points, color):
        xy = pad + (points - lo) / span * np.array([w - 2 * pad, h - 2 * pad])
        return "".join(f'<circle cx="{x:.1f}" cy="{h - y:.1f}" r="3" />' for x, y in xy).join(
            [f'<g fill="{color}" fill-opacity="0.55" stroke="var(--surface)" stroke-width="1">', "</g>"])

    return (f'<svg viewBox="0 0 {w} {h}" style="max-width:{w}px" role="img" '
            f'aria-label="PCA projection of real and puppet rows">'
            f'<rect x="0" y="0" width="{w}" height="{h}" fill="none" stroke="var(--grid)"/>'
            f'{dots(real, "var(--s1)")}{dots(pup, "var(--s2)")}</svg>')


def render_html(report: dict, title: str) -> str:
    if report.get("kind") == "matrix":
        from .omics_report import render_matrix_html

        return render_matrix_html(report, title)
    p, f = report["privacy"], report["fidelity"]
    fid_status = f.get("column_status", "info")
    assoc = f.get("associations", {})
    copies = p.get("puppet_copies") or {}
    tiles = [
        ("Privacy", p["status"], p["label"].capitalize(), "Worst of the checks below"),
        ("Fidelity", fid_status, FIDELITY_LABEL.get(fid_status, "n/a").capitalize(),
         f"Column similarity {f.get('similarity', 0):.2f}"),
        ("Associations", assoc.get("status", "info"),
         f"Δ {assoc.get('mean_abs_diff', 0):.2f}" if assoc.get("status") not in (None, "info") else "Not kept",
         "Mean change in pairwise association" if assoc.get("status") not in (None, "info")
         else f"By design at “{report['fidelity_level']}”"),
    ]
    tiles_html = "".join(
        f'<div class="tile"><div class="label">{_e(label)}</div><div class="value">{_badge(status)}{_e(value)}</div>'
        f'<div class="note">{_e(note)}</div></div>' for label, status, value, note in tiles)
    checks_html = "".join(
        f'<li>{_badge(c["status"])}<div><b>{_e(c["name"])}</b><span class="d">{_e(c["detail"])}</span></div></li>'
        for c in p["checks"])
    copies_html = ""
    if copies:
        copies_html = (f'<p class="note">In the puppet itself, {copies["copies"]:,} of {copies["rows"]:,} rows equal a '
                       f'real record over the {copies["columns"]} compared columns, {copies["unique_copies"]:,} of '
                       'them a one-of-a-kind record. Compare with the holdout test above to judge whether that is '
                       'more than chance.</p>')
    inf = p["evaluation"].get("inference", {}) if isinstance(p["evaluation"], dict) else {}
    inf_rows = "".join(
        f'<tr><td>{_e(r["column"])}</td><td class="n">{r["success_train"]:.0%}</td>'
        f'<td class="n">{r["success_holdout"]:.0%}</td><td class="n">{r["risk"]:.0%} ± {r["ci"]:.0%}</td>'
        f'<td>{_badge(r["status"])}</td></tr>' for r in inf.get("columns", []))
    inf_html = (f'<details><summary>Attribute inference by column</summary><div class="card"><table><thead><tr>'
                f'<th>Secret column</th><th class="n">Guessed right (source rows)</th>'
                f'<th class="n">(unseen rows)</th><th class="n">Risk</th><th></th></tr></thead>'
                f'<tbody>{inf_rows}</tbody></table></div></details>') if inf_rows else ""

    charts = "".join(
        f'<div class="chart"><h3>{_e(c["column"])}</h3>{_num_chart(c) if c["kind"] == "num" else _cat_chart(c)}</div>'
        for c in f.get("charts", []))
    more = len(f.get("columns", [])) - len(f.get("charts", []))
    more_html = f'<p class="note">Showing {len(f.get("charts", []))} of {len(f["columns"])} columns.</p>' if more > 0 else ""
    col_rows = "".join(
        f'<tr><td>{_e(c["column"])}</td><td>{c["metric"]}</td><td class="n">{c["distance"]:.3f}</td>'
        f'<td class="n">{c["missing_real"]:.1%}</td><td class="n">{c["missing_puppet"]:.1%}</td></tr>'
        for c in f.get("columns", [])[:500])
    legend = ('<div class="legend"><span><i style="background:var(--s1)"></i>Real</span>'
              '<span><i style="background:var(--s2)"></i>Puppet</span></div>')
    assoc_note = ("" if assoc.get("status") not in (None, "info") else
                  f'<p class="note">At “{_e(report["fidelity_level"])}” columns are generated independently, '
                  'so associations are expected to vanish. Use “joint” to keep them.</p>')
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Puppet report</title><style>{CSS}</style></head>
<body><main>
<h1>Puppet report</h1>
<p class="sub">{_e(title)} · fidelity “{_e(report['fidelity_level'])}” · {report['rows_real']:,} real rows → {report['rows_puppet']:,} puppet rows</p>
<div class="warn-banner">This report summarizes the real data. Keep it local, like the key and mapping files; share only the puppet.</div>
<div class="tiles">{tiles_html}</div>

<h2>Privacy</h2>
<ul class="checks">{checks_html}</ul>
{copies_html}
{inf_html}

<h2>Fidelity: column by column</h2>
{legend}
<div class="grid">{charts}</div>
{more_html}
<details><summary>Table view</summary><div class="card"><table><thead><tr><th>Column</th><th>Metric</th>
<th class="n">Distance (0 = identical)</th><th class="n">Missing, real</th><th class="n">Missing, puppet</th></tr></thead>
<tbody>{col_rows}</tbody></table></div></details>

<h2>Fidelity: associations between columns</h2>
{assoc_note}
<div class="card">{_heatmap(assoc) if assoc else ''}</div>

<h2>Fidelity: overall shape (PCA)</h2>
<p class="note">Real and puppet rows projected on the real data's first two principal components. Overlapping clouds mean similar overall structure.</p>
{legend}
<div class="card">{_scatter(f.get('pca'))}</div>
</main></body></html>
"""
