"""Models for synthesized columns.

A model is fitted once from one or more real columns and then turns uniforms
u in [0, 1) into puppet values, so the same models serve all three fidelity levels:
"shape" and "marginals" feed independent uniforms, "joint" feeds correlated
ones from the Gaussian copula. Each model keeps only a compact summary
(a quantile grid, level counts), never the real rows.

Missingness is drawn separately (rate p_missing). In joint mode each column
with missing values gets its own indicator dimension in the copula, so *whether*
a value is missing can depend on other columns without distorting the
correlations between the values themselves.

Nothing here resamples real values verbatim:
- numbers and dates are drawn uniformly within a trimmed range ("shape") or
  from the interpolated quantile function plus kernel noise ("marginals",
  "joint"), clipped to the 1st-99th percentile so outliers never appear;
- category levels seen fewer than `rare_threshold` times are merged into
  RARE_CATEGORY;
- free text becomes placeholder words of similar length;
- IDs become fresh values with the same formats.

Every model works on a block of k columns through 2D arrays (rows x k).
Numeric and date columns share blocks, so a 20,000-gene matrix is fitted and
sampled with a handful of vectorized numpy calls instead of 20,000 small ones;
the other types are one column per model.
"""

from __future__ import annotations

import warnings as warnings_module

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
from scipy.special import ndtr, ndtri

from .config import ColumnSpec
from .infer import ISO8601, parse_numeric_block, to_datetime, to_float
from .pseudonym import fresh_ids

RARE_CATEGORY = "RARE_CATEGORY"
DEFAULT_BOUNDS = (0.01, 0.99)
GRID_SIZE = 2001
MAX_ID_EXAMPLES = 10_000

LOREM = np.array((
    "lorem ipsum dolor sit amet consectetur adipiscing elit sed do eiusmod tempor "
    "incididunt ut labore et dolore magna aliqua enim ad minim veniam quis nostrud "
    "exercitation ullamco laboris nisi aliquip ex ea commodo consequat duis aute irure "
    "in reprehenderit voluptate velit esse cillum fugiat nulla pariatur excepteur sint "
    "occaecat cupidatat non proident sunt culpa qui officia deserunt mollit anim id est"
).split(), dtype=object)


def parse_values(s: pd.Series, spec: ColumnSpec, warnings: list[str] | None = None) -> pd.Series:
    """Text cells -> typed values for the column's inferred type."""
    if spec.type in ("integer", "count", "continuous"):
        x, bad = to_float(s)
        if bad and warnings is not None:
            warnings.append(f"{spec.name}: {bad} value(s) are not numbers and were treated as missing")
        out = pd.Series(x, index=s.index)
        if spec.type == "continuous" or np.any(np.mod(x[~np.isnan(x)], 1) != 0):
            return out  # integer columns with stray decimals stay exact
        return out.astype("Int64")
    if spec.type == "date":
        out = to_datetime(s, spec.params.get("date_format"))
        bad = int(s.notna().sum() - out.notna().sum())
        if bad and warnings is not None:
            warnings.append(f"{spec.name}: {bad} value(s) do not match the date format and were treated as missing")
        return out
    return s


def parse_floats(s: pd.Series, spec: ColumnSpec, warnings: list[str] | None = None) -> np.ndarray:
    """Like parse_values, but straight to a float array (dates as epoch seconds)."""
    if spec.type == "date":
        arr = pa.array(s, type=pa.string(), from_pandas=True)
        fmt = spec.params.get("date_format")
        ts = pc.strptime(arr, format=fmt, unit="s", error_is_null=True) if fmt and fmt != ISO8601 else \
            pa.array(to_datetime(s, fmt).to_numpy("datetime64[s]"))
        out = pc.cast(ts, pa.int64()).to_numpy(zero_copy_only=False).astype(float)
        bad = (len(arr) - arr.null_count) - (len(ts) - ts.null_count)
        if bad and warnings is not None:
            warnings.append(f"{spec.name}: {bad} value(s) do not match the date format and were treated as missing")
        return out
    x, bad = to_float(s)
    if bad and warnings is not None:
        warnings.append(f"{spec.name}: {bad} value(s) are not numbers and were treated as missing")
    return x if spec.type == "continuous" else np.round(x)


def parse_block(frame: pd.DataFrame, specs: list[ColumnSpec], warnings: list[str] | None = None) -> np.ndarray:
    """parse_floats for many columns at once: rows x columns, numbers parsed in one pass."""
    out = np.empty((len(frame), len(specs)))
    numeric = [j for j, s in enumerate(specs) if s.type != "date"]
    values, bad, _ = parse_numeric_block(frame, [specs[j].name for j in numeric], with_decimals=False)
    for col, j in enumerate(numeric):
        out[:, j] = values[:, col] if specs[j].type == "continuous" else np.round(values[:, col])
        if bad[col] and warnings is not None:
            warnings.append(f"{specs[j].name}: {bad[col]} value(s) are not numbers and were treated as missing")
    for j, spec in enumerate(specs):
        if spec.type == "date":
            out[:, j] = parse_floats(frame[spec.name], spec, warnings)
    return out


def _quantiles(xs: np.ndarray, n_obs: np.ndarray, probs: np.ndarray) -> np.ndarray:
    """Linear-interpolated quantiles from column-sorted data (NaNs last).
    `probs` broadcasts against (P, columns); returns (P, columns)."""
    pos = probs * (n_obs - 1)
    i = np.clip(np.floor(pos).astype(np.int64), 0, np.maximum(n_obs - 1, 0))
    j = np.minimum(i + 1, np.maximum(n_obs - 1, 0))
    i, j = np.broadcast_arrays(i, j)
    frac = pos - i
    return np.take_along_axis(xs, i, 0) * (1 - frac) + np.take_along_axis(xs, j, 0) * frac


def int_series(x: np.ndarray) -> pd.Series:
    """Float array with NaN -> nullable Int64, without pandas' generic conversion."""
    missing = np.isnan(x)
    return pd.Series(pd.arrays.IntegerArray(np.where(missing, 0, x).astype(np.int64), missing))


def _rank_uniforms(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Per-column ranks scaled to (0, 1), ties broken at random; NaN stays NaN."""
    shuffle = np.argsort(rng.random(x.shape), axis=0)
    order = np.take_along_axis(shuffle, np.argsort(np.take_along_axis(x, shuffle, 0), axis=0, kind="stable"), 0)
    ranks = np.empty(x.shape)
    np.put_along_axis(ranks, order, np.arange(x.shape[0], dtype=float)[:, None], axis=0)
    observed = ~np.isnan(x)
    u = (ranks + 0.5) / np.maximum(observed.sum(axis=0), 1)  # NaNs sort last, so ranks fit
    return np.where(observed, u, np.nan)


def interval_means(edges: np.ndarray) -> np.ndarray:
    """E[Z | Z in bucket i] for a standard normal Z cut at quantiles `edges` (0..1)."""
    z = ndtri(np.clip(edges, 0, 1))
    pdf = np.exp(-0.5 * np.nan_to_num(z, posinf=0, neginf=0) ** 2) / np.sqrt(2 * np.pi)
    pdf[np.isinf(z)] = 0.0
    width = np.diff(edges)
    return np.where(width > 0, (pdf[:-1] - pdf[1:]) / np.where(width > 0, width, 1), 0.0)


def interval_sd(edges: np.ndarray) -> float:
    """sd of E[Z | bucket]: the factor by which bucketing shrinks Z's correlations."""
    return float(np.sqrt(np.sum(np.diff(edges) * interval_means(edges) ** 2)))


class ColumnModel:
    """A model for the columns `columns`; all arrays are (rows x len(columns))."""

    joint = False  # takes part in the joint copula
    columns: list[str]
    p_missing: np.ndarray

    def scores(self, frame: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
        """Uniform scores of real rows (NaN where missing), for fitting the copula."""
        raise NotImplementedError

    def attenuation(self) -> np.ndarray:
        """Per column, how much the scores shrink correlations with the latent normal (1 = not at all)."""
        return np.ones(len(self.columns))

    def generate(self, u: np.ndarray, rng: np.random.Generator, fidelity: str,
                 missing: np.ndarray) -> np.ndarray:
        """Raw values for uniforms `u`; cells flagged in `missing` come out missing."""
        raise NotImplementedError

    def finalize(self, raw: np.ndarray) -> dict[str, pd.Series]:
        raise NotImplementedError


class NumericModel(ColumnModel):
    """A block of continuous, integer, count and date columns (dates as seconds).

    Keeps, per column, a quantile grid (at most GRID_SIZE points), the trimmed
    range, a kernel bandwidth and the missing rate.
    """

    joint = True

    def __init__(self, specs: list[ColumnSpec], df: pd.DataFrame, warnings: list[str]):
        with np.errstate(all="ignore"), warnings_module.catch_warnings():
            warnings_module.simplefilter("ignore", RuntimeWarning)  # all-NaN / single-value columns
            self._fit(specs, df, warnings)

    def _fit(self, specs, df, warnings):
        self.specs = specs
        self.columns = [s.name for s in specs]
        x = parse_block(df, specs, warnings)
        missing = np.isnan(x)
        self.p_missing = missing.mean(axis=0)
        n_obs = (~missing).sum(axis=0)
        self.empty = n_obs == 0
        # Counts and strongly right-skewed non-negative values are modeled on a log1p
        # scale, so the kernel noise is proportional to the value: zeros stay zeros and
        # a count of 2 million isn't smoothed with the same width as a count of 3.
        mean, sd = np.nanmean(x, axis=0), np.nanstd(x, axis=0)
        skew = np.nanmean((x - mean) ** 3, axis=0) / np.where(sd > 0, sd, 1) ** 3
        nonneg = np.nanmin(np.where(missing, np.inf, x), axis=0) >= 0
        kinds = np.array([s.type for s in specs])
        self.log = ~self.empty & nonneg & ((kinds == "count") | ((kinds != "date") & (skew > 2)))
        x[:, self.log] = np.log1p(x[:, self.log])
        # One sort serves every quantile below.
        xs = np.sort(np.where(self.empty, 0.0, x), axis=0)
        n_obs = np.where(self.empty, len(x), n_obs)
        size = int(min(GRID_SIZE, max(n_obs.max(), 2)))
        self.grid = _quantiles(xs, n_obs, np.linspace(0, 1, size)[:, None])
        bounds = np.array([s.params.get("bounds_quantiles", DEFAULT_BOUNDS) for s in specs], dtype=float)
        self.lo = _quantiles(xs, n_obs, bounds[None, :, 0])[0]
        self.hi = _quantiles(xs, n_obs, bounds[None, :, 1])[0]
        # Silverman's rule of thumb, per column.
        q25, q75 = _quantiles(xs, n_obs, np.array([[0.25], [0.75]]))
        sd = np.nanstd(x, axis=0, ddof=1) if len(x) > 1 else np.zeros(len(specs))
        iqr = q75 - q25
        scale = np.where(iqr > 0, np.minimum(sd, iqr / 1.34), sd)
        self.h = np.where(n_obs >= 2, 0.9 * np.nan_to_num(scale) * np.maximum(n_obs, 1) ** -0.2, 0.0)
        # Discrete scales (1-10 scores, 0-5 counts): every possible value is a real value
        # anyway, and noise would only smear the spikes (59% at 1 became 26% in testing).
        in_range = np.arange(len(xs) - 1)[:, None] < (n_obs - 1)[None, :]
        distinct = 1 + ((np.diff(xs, axis=0) != 0) & in_range).sum(axis=0)
        self.h[np.isin(kinds, ["integer", "count"]) & (distinct <= 20)] = 0.0

    def scores(self, frame, rng):
        """Tied values (ordinal scales piled at 1, counts piled at 0) score at the
        latent normal's conditional mean of their tie group, like category levels;
        breaking ties at random instead adds noise and shrinks correlations."""
        x = parse_block(frame, self.specs)
        u = np.full(x.shape, np.nan)
        self._attenuation = np.ones(x.shape[1])
        for j in range(x.shape[1]):
            observed = ~np.isnan(x[:, j])
            if not observed.any():
                continue
            _, inverse, counts = np.unique(x[observed, j], return_inverse=True, return_counts=True)
            if len(counts) == observed.sum():  # no ties: plain normal scores of the ranks
                u[observed, j] = (inverse + 0.5) / len(counts)
                continue
            edges = np.concatenate([[0.0], np.cumsum(counts) / observed.sum()])
            u[observed, j] = ndtr(interval_means(edges)[inverse])
            self._attenuation[j] = interval_sd(edges)
        return u

    def attenuation(self) -> np.ndarray:
        return getattr(self, "_attenuation", np.ones(len(self.columns)))

    def generate(self, u, rng, fidelity, missing):
        if fidelity == "shape":
            x = self.lo + u * (self.hi - self.lo)
        else:
            pos = u * (len(self.grid) - 1)
            i = np.clip(pos.astype(np.int64), 0, len(self.grid) - 2)
            frac = pos - i
            base = (np.take_along_axis(self.grid, i, 0) * (1 - frac)
                    + np.take_along_axis(self.grid, i + 1, 0) * frac)
            x = base + rng.standard_normal(u.shape) * self.h
            # Redraw noise that pushes values out of range (only those cells).
            k = x.shape[1]
            bad = np.flatnonzero((x < self.lo) | (x > self.hi))
            for _ in range(10):
                if len(bad) == 0:
                    break
                col = bad % k
                x.flat[bad] = base.flat[bad] + rng.standard_normal(len(bad)) * self.h[col]
                bad = bad[(x.flat[bad] < self.lo[col]) | (x.flat[bad] > self.hi[col])]
            np.clip(x, self.lo, self.hi, out=x)
        x[:, self.log] = np.expm1(x[:, self.log])
        x[missing] = np.nan
        x[:, self.empty] = np.nan
        return x

    def finalize(self, raw):
        out = {}
        for j, spec in enumerate(self.specs):
            col = raw[:, j]
            if spec.type == "continuous":
                out[spec.name] = pd.Series(np.round(col, spec.params.get("decimals", 6)))
            elif spec.type == "date":
                fmt = spec.params.get("date_format") or ""
                timed = "%H" in fmt or (fmt == ISO8601 and any(int(n) > 10 for n in spec.params.get("iso_precision", {})))
                step = 60 if fmt == ISO8601 and timed else 1 if timed else 86400
                out[spec.name] = pd.Series(pd.to_datetime(np.round(col / step) * step, unit="s"))
            else:
                out[spec.name] = int_series(np.round(col))
        return out


class CategoricalModel(ColumnModel):
    joint = True

    def __init__(self, spec: ColumnSpec, s: pd.Series, rare_threshold: int, warnings: list[str]):
        self.columns = [spec.name]
        counts = s.value_counts()
        rare = counts[counts < rare_threshold]
        if len(rare):
            counts = counts[counts >= rare_threshold]
            counts[RARE_CATEGORY] = rare.sum()
            counts = counts.sort_values(ascending=False, kind="stable")
            warnings.append(
                f"{spec.name}: merged {len(rare)} rare level(s) (fewer than {rare_threshold} rows each) "
                f"into {RARE_CATEGORY}"
            )
        self.levels = counts.index.astype(object).to_numpy()
        self.counts = counts.to_numpy(float)
        self.p_missing = np.array([s.isna().mean()])

    def _edges(self, fidelity: str) -> np.ndarray:
        """Cumulative edges [0, ..., 1]; level i covers [edges[i], edges[i + 1])."""
        p = np.full(len(self.levels), 1.0) if fidelity == "shape" else self.counts + 0.5
        return np.concatenate([[0.0], np.cumsum(p / p.sum())])

    def scores(self, frame, rng):
        """Each level scores at its latent normal's conditional mean, E[Z | level];
        `attenuation` then undoes the shrinkage this causes in correlations."""
        s = frame[self.columns[0]]
        codes = pd.Index(self.levels).get_indexer(s.astype(object)).astype(np.int64)
        observed = s.notna().to_numpy().copy()
        if RARE_CATEGORY in self.levels:  # merged rare levels
            codes[(codes < 0) & observed] = list(self.levels).index(RARE_CATEGORY)
        observed &= codes >= 0
        u = np.full(len(codes), np.nan)
        u[observed] = ndtr(interval_means(self._edges("marginals"))[codes[observed]])
        return u[:, None]

    def attenuation(self) -> np.ndarray:
        return np.array([interval_sd(self._edges("marginals"))])

    def generate(self, u, rng, fidelity, missing):
        codes = np.clip(np.searchsorted(self._edges(fidelity), u, side="right") - 1, 0, len(self.levels) - 1)
        codes[missing] = -1
        return codes

    def finalize(self, raw):
        codes = raw[:, 0]
        name = self.columns[0]
        num = pd.to_numeric(pd.Series(self.levels), errors="coerce")
        if len(self.levels) and num.notna().all():  # numerically coded (stage 1-4, 0/1 flags)
            values = np.where(codes < 0, np.nan, num.to_numpy(float)[np.maximum(codes, 0)])
            integral = np.all(np.mod(num, 1) == 0)
            return {name: int_series(values) if integral else pd.Series(values)}
        return {name: pd.Series(pd.Categorical.from_codes(codes, categories=self.levels))}


class TextModel(ColumnModel):
    def __init__(self, spec: ColumnSpec, s: pd.Series):
        self.columns = [spec.name]
        words = pc.utf8_split_whitespace(pa.array(s.dropna(), type=pa.string(), from_pandas=True))
        words = pc.list_value_length(words).to_numpy(zero_copy_only=False).astype(float)
        self.p_missing = np.array([s.isna().mean()])
        self.grid = np.sort(words) if len(words) <= GRID_SIZE else np.quantile(words, np.linspace(0, 1, GRID_SIZE))
        self.max_words = int(min(self.grid.max(), 200))

    def generate(self, u, rng, fidelity, missing):
        u, missing = u[:, 0], missing[:, 0]
        k = np.interp(u * (len(self.grid) - 1), np.arange(len(self.grid)), self.grid)
        k = np.clip(np.round(k + rng.normal(0, 0.5, len(u))), 1, self.max_words).astype(int)
        # A small pool of placeholder sentences per length, picked from per row.
        pool_rng = np.random.default_rng(0)
        pool_size = 64
        pool = np.empty((self.max_words + 1, pool_size), dtype=object)
        for length in range(1, self.max_words + 1):
            for j in range(pool_size):
                sentence = " ".join(pool_rng.choice(LOREM, length))
                pool[length, j] = sentence[0].upper() + sentence[1:]
        out = pool[k, rng.integers(0, pool_size, len(u))]
        out[missing] = None
        return out[:, None]

    def finalize(self, raw):
        return {self.columns[0]: pd.Series(raw[:, 0])}


class IdModel(ColumnModel):
    """IDs (and gene IDs) set to synthesize: fresh values in the real formats."""

    def __init__(self, spec: ColumnSpec, s: pd.Series, rng: np.random.Generator):
        self.columns = [spec.name]
        values = s.dropna()
        if len(values) > MAX_ID_EXAMPLES:
            values = values.sample(MAX_ID_EXAMPLES, random_state=rng.integers(1 << 31))
        self.examples = values.astype(object).to_numpy()
        self.p_missing = np.array([s.isna().mean()])
        self.repeats = s.value_counts().to_numpy()  # rows per ID (repeated measures)

    def generate(self, u, rng, fidelity, missing):
        out = repeat_like(lambda k: fresh_ids(self.examples, k, rng), self.repeats, len(u), rng)
        out[missing[:, 0]] = None
        return out[:, None]

    def finalize(self, raw):
        return {self.columns[0]: pd.Series(raw[:, 0])}


def repeat_like(make_ids, repeats: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """n values from new IDs, each used as many times as a randomly picked real ID was
    (so patients seen at several visits stay that way). `make_ids(k)` returns k distinct IDs."""
    if len(repeats) == 0 or repeats.max() <= 1:
        return np.asarray(make_ids(n), dtype=object)
    counts = rng.choice(repeats, size=int(n / repeats.mean() * 1.2) + 10)
    while counts.sum() < n:
        counts = np.concatenate([counts, rng.choice(repeats, size=len(counts))])
    counts = counts[: np.searchsorted(np.cumsum(counts), n) + 1]
    ids = np.repeat(np.asarray(make_ids(len(counts)), dtype=object), counts)[:n]
    return ids[rng.permutation(n)]


class EmptyModel(ColumnModel):
    def __init__(self, spec: ColumnSpec):
        self.columns = [spec.name]
        self.p_missing = np.array([1.0])

    def generate(self, u, rng, fidelity, missing):
        return np.full((len(u), 1), None, dtype=object)

    def finalize(self, raw):
        return {self.columns[0]: pd.Series(raw[:, 0])}


NUMERIC_KINDS = ("continuous", "integer", "count", "date")


def build_models(df: pd.DataFrame, specs: list[ColumnSpec], rare_threshold: int, seed: int,
                 warnings: list[str], block_cells: int) -> list[ColumnModel]:
    """One model per non-numeric column; numeric/date columns in blocks of at most
    `block_cells` cells (rows x columns), to bound memory on tall tables."""
    models: list[ColumnModel] = []
    numeric = []
    for spec in specs:
        s = df[spec.name]
        threshold = spec.params.get("rare_threshold", rare_threshold)
        if spec.type == "empty" or s.notna().sum() == 0:
            models.append(EmptyModel(spec))
        elif spec.type in NUMERIC_KINDS:
            numeric.append(spec)
        elif spec.type == "categorical":
            models.append(CategoricalModel(spec, s, threshold, warnings))
        elif spec.type == "text":
            models.append(TextModel(spec, s))
        else:
            models.append(IdModel(spec, s, np.random.default_rng([seed, len(models)])))
    width = max(1, block_cells // max(len(df), 1))
    for i in range(0, len(numeric), width):
        models.append(NumericModel(numeric[i:i + width], df, warnings))
    return models
