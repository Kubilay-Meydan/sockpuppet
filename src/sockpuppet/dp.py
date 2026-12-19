"""Differential privacy for tables (opt-in: ``config.dp``).

With ``dp`` set, every synthesized column is fitted only through noisy, person-level
measurements, so the puppet is (epsilon, delta)-differentially private: adding or
removing one person (one *unit*: a subject ID such as USUBJID, else one row) changes
the probability of any puppet by at most a factor e^epsilon, plus delta.

How
---
- **Person-level weights.** Each unit's rows carry weight 1 / (its number of rows), after
  keeping at most ``max_rows_per_unit`` rows per unit. Whatever a person contributes to a
  histogram therefore sums to at most 1, so every histogram has L1 and L2 sensitivity 1,
  however many rows (visits, lab tests) a subject has.
- **Gaussian noise, zCDP accounting.** Each histogram gets Gaussian noise; the costs add
  up in zero-concentrated DP (rho) and are converted to (epsilon, delta) once. The total
  is split evenly across columns (and, in a set of tables, across the tables that hold
  the unit column).
- **Numbers and dates**: a range found from a noisy histogram over powers of two, refined
  by a noisy linear histogram, then a 64-bin noisy histogram (one bin per value for small
  integer ranges) with a bin for missing values. Puppets are drawn from the histogram.
- **Categories**: noisy person-weighted counts. A label is released only if its noisy count
  clears a threshold set so that a label held by one person alone leaks with probability
  below its share of delta; the rest is merged into RARE_CATEGORY. Labels listed in
  ``params["dp_labels"]`` (for example CDISC Controlled Terminology) are public and need
  no threshold.
- **IDs**: fresh values in ID *shapes* ("99-999-9999") released the same way as labels.
  The unit column draws from one pool of fresh IDs, shared by every table of a set, so
  puppets still join on it.
- **Free text**: placeholder words, with a noisy histogram of word counts.
- **Secret noise.** The noise is drawn from the seed *and* the local secret key, so the
  same seed and key give the same puppet, but nobody without the key can recompute the
  noise and subtract it.
- **Who is a person.** ``unit`` names the column; left out (or "auto"), it is the ID
  column whose name says it identifies people (USUBJID, subject_id, PATIENT...). In a set
  of tables the person key is found by value as well as name, and tables without it are
  linked to people through another key where possible (see datasets.make_bundle).

Treated as public (the schema): column names, types and formats, the number of rows,
the number of units, whether the unit column is unique per row, and missing-value codes.
Keep, pseudonymize and generalize use real values, so under DP those columns are
synthesized instead (with a warning). Joint level and omics matrices aren't supported.
"""

from __future__ import annotations

import hashlib
import hmac
import math
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.special import ndtri

from .config import ColumnSpec, ConfigError, PuppetConfig
from .infer import ISO8601, has_id_hint, is_person_name, iso_lengths
from .models import (GRID_SIZE, RARE_CATEGORY, CategoricalModel, ColumnModel, EmptyModel, NumericModel, TextModel,
                     parse_floats)
from .pseudonym import fresh_ids

DEFAULT_DELTA = 1e-6
DEFAULT_MAX_ROWS = 100
BINS = 64
MAX_WORDS = 200
# Powers of two from 2^-20 to 2^63, both signs: a public grid that finds any column's
# range; a second, linear histogram inside it then narrows it down.
_POW = 2.0 ** np.arange(-12, 41)  # 0.00024 to 1.1e12 (dates are seconds: about 1.7e9); beyond goes to the ends
RANGE_EDGES = np.concatenate([-_POW[::-1], [0.0], _POW])
FALLBACK_ID_SHAPE = "ID-999999"


# --- settings and accounting ---------------------------------------------------------------

def settings(config: PuppetConfig) -> dict:
    """`unit`: a column name; "auto" (also when left out) to detect it; None or "" for one
    row per person."""
    d = dict(config.dp or {})
    unit = d.get("unit", "auto")
    return {"epsilon": float(d.get("epsilon", 1.0)), "delta": float(d.get("delta", DEFAULT_DELTA)),
            "unit": unit or None, "unit_label": d.get("unit_label"),
            "max_rows_per_unit": int(d.get("max_rows_per_unit", DEFAULT_MAX_ROWS))}


def detect_unit(df: pd.DataFrame, config: PuppetConfig) -> str | None:
    """The column naming people: an ID column whose name says so (USUBJID, subject_id,
    PATIENT, donor). One that repeats (several rows per person) wins over one that doesn't."""
    found = [s.name for s in config.columns if s.name in df.columns and s.action != "drop"
             and is_person_name(s.name) and (s.type == "id" or has_id_hint(s.name))]
    if not found:
        return None
    repeats = [c for c in found if df[c].dropna().duplicated().any()]
    return (repeats or found)[0]


def resolve(config: PuppetConfig, df: pd.DataFrame) -> PuppetConfig:
    """`config` with the unit settled: "auto" becomes the detected column (or none)."""
    if not config.dp or settings(config)["unit"] != "auto":
        return config
    from dataclasses import replace

    return replace(config, dp={**config.dp, "unit": detect_unit(df, config)})


def noise_rng(secret_key: bytes, seed: int, tag: str) -> np.random.Generator:
    """The generator for DP noise: secret, but reproducible with the same key and seed."""
    digest = hmac.new(secret_key, f"sockpuppet-dp|{seed}|{tag}".encode(), hashlib.sha256).digest()
    return np.random.default_rng(int.from_bytes(digest, "big"))


def id_like_names(columns) -> list[str]:
    """Column names that look like IDs of their own (P001, P002, ... in a wide table):
    names are copied as they are, so these would carry identifiers past the guarantee."""
    names = [str(c) for c in columns]
    shapes = pd.Series([re.sub(r"[a-z]", "a", re.sub(r"[A-Z]", "A", re.sub(r"\d", "9", n))) for n in names])
    counts = shapes[shapes.str.contains("9")].value_counts()
    if counts.empty or counts.iloc[0] < 5 or counts.iloc[0] < 0.3 * len(names):
        return []
    return [n for n, s in zip(names, shapes) if s == counts.index[0]]


def validate(config: PuppetConfig, data_columns=None) -> None:
    if not config.dp:
        return
    s = settings(config)
    if not 0 < s["epsilon"] <= 100:
        raise ConfigError("differential privacy: epsilon must be between 0 and 100")
    if not 0 < s["delta"] < 0.01:
        raise ConfigError("differential privacy: delta must be above 0 and below 0.01")
    if s["max_rows_per_unit"] < 1:
        raise ConfigError("differential privacy: max_rows_per_unit must be at least 1")
    if config.fidelity == "joint":
        raise ConfigError("differential privacy works at Shape or Marginals level; Joint isn't supported yet")
    if config.matrix:
        raise ConfigError("differential privacy is for tables; omics matrices aren't supported yet")
    if s["unit"] and s["unit"] != "auto" and data_columns is not None and s["unit"] not in set(data_columns):
        raise ConfigError(f"differential privacy: the unit column {s['unit']!r} is not in the data")


def rho_for(epsilon: float, delta: float) -> float:
    """The zCDP budget rho whose (epsilon, delta) conversion is exactly the target:
    epsilon = rho + 2 sqrt(rho ln(1/delta))  (Bun & Steinke 2016, Prop. 1.3)."""
    log = math.log(1 / delta)
    a = -math.sqrt(log) + math.sqrt(log + epsilon)
    return a * a


def epsilon_for(rho: float, delta: float) -> float:
    return rho + 2 * math.sqrt(rho * math.log(1 / delta))


def sigma_for(rho: float, sensitivity: float = 1.0) -> float:
    """Gaussian noise for an L2-sensitivity query that may cost `rho`: rho = Δ² / (2σ²)."""
    return sensitivity / math.sqrt(2 * rho)


@dataclass
class Budget:
    """One table's share: rho for noisy measurements, delta for releasing labels and ID
    shapes that might belong to one person only."""
    rho: float
    delta_select: float
    spent: dict = field(default_factory=dict)

    def take(self, column: str, rho: float) -> float:
        self.spent[column] = self.spent.get(column, 0.0) + rho
        return sigma_for(rho)


def split(config: PuppetConfig, tables: int = 1) -> tuple[float, float]:
    """(rho, delta for label selection) for one of `tables` tables sharing a unit."""
    s = settings(config)
    rho = rho_for(s["epsilon"], s["delta"] / 2) / max(tables, 1)
    return rho, s["delta"] / 2 / max(tables, 1)


# --- person-level weights ------------------------------------------------------------------

def unit_rows(df: pd.DataFrame, unit: str | None, max_rows: int, rng: np.random.Generator):
    """Rows used for fitting and their weights: each unit's rows (at most `max_rows`,
    picked at random) weigh 1 / (their number), so a unit adds at most 1 to any histogram.
    Rows without a unit value, or tables without a unit column, count one row per person."""
    n = len(df)
    if not unit or unit not in df.columns:
        return np.arange(n), np.ones(n)
    codes, _ = pd.factorize(df[unit])
    lone = codes < 0
    codes = codes.astype(np.int64)
    codes[lone] = codes.max(initial=-1) + 1 + np.arange(lone.sum())
    order = rng.permutation(n)
    rank = pd.Series(codes[order]).groupby(codes[order]).cumcount().to_numpy()
    keep = np.sort(order[rank < max_rows])
    per_unit = np.bincount(codes[keep])
    return keep, 1.0 / per_unit[codes[keep]]


def noisy_hist(codes: np.ndarray, w: np.ndarray, n_bins: int, sigma: float, rng: np.random.Generator) -> np.ndarray:
    return np.bincount(codes, weights=w, minlength=n_bins)[:n_bins] + rng.normal(0.0, sigma, n_bins)


def _bins(x: np.ndarray, edges: np.ndarray) -> np.ndarray:
    return np.clip(np.searchsorted(edges, x, side="right") - 1, 0, len(edges) - 2)


def _passes(c: np.ndarray, sigma: float, false_rate: float = 0.002) -> np.ndarray:
    """Bins whose noisy count is clearly above noise: all empty bins together pass with
    probability `false_rate`."""
    return c > sigma * ndtri(1 - false_rate / len(c))


def _occupied(c: np.ndarray, sigma: float) -> tuple[int, int]:
    """The run of bins around the fullest one, grown outwards through bins that pass (one
    empty bin may be stepped over), so a lone noisy bin far away can't stretch the range.
    Post-processing of the noisy counts: costs nothing."""
    ok = _passes(c, sigma)
    m = int(np.argmax(c))
    ok[m] = True
    a = b = m
    while a > 0 and (ok[a - 1] or (a > 1 and ok[a - 2])):
        a -= 1 if ok[a - 1] else 2
    while b < len(c) - 1 and (ok[b + 1] or (b < len(c) - 2 and ok[b + 2])):
        b += 1 if ok[b + 1] else 2
    return a, b


def _no_noise_missing(count: float, sigma: float) -> float:
    """A missing-value count within two noise widths of zero is taken as zero, so complete
    columns don't get holes from noise alone (post-processing: free)."""
    return float(count) if count > 2 * sigma else 0.0


def select_threshold(sigma: float, delta: float, max_rows: int) -> float:
    """Release threshold for labels: one person's labels weigh 1 in total, spread over at
    most `max_rows` labels, so a label held by that person alone clears the threshold with
    probability at most delta in all."""
    return 1.0 + sigma * float(ndtri(1 - delta / max(max_rows, 1)))


# --- models ----------------------------------------------------------------------------------

class DPNumericModel(ColumnModel):
    """One number or date column from noisy person-weighted histograms."""

    joint = False

    def __init__(self, spec: ColumnSpec, s: pd.Series, w: np.ndarray, budget: Budget, rho: float,
                 rng: np.random.Generator, warnings: list[str]):
        self.specs, self.columns = [spec], [spec.name]
        self.params: dict = {}
        x = parse_floats(s, spec)
        observed = ~np.isnan(x)
        iso = spec.type == "date" and spec.params.get("date_format") == ISO8601
        bounds = spec.params.get("dp_bounds")
        shares = {"range": 0.25, "refine": 0.1, "hist": 0.55, "iso": 0.1} if iso else \
            {"range": 0.25, "refine": 0.1, "hist": 0.65}
        if bounds:  # public bounds: nothing spent finding the range
            shares = {"hist": 0.9 if iso else 1.0, **({"iso": 0.1} if iso else {})}
            lo, hi = float(bounds[0]), float(bounds[1])
        else:
            xo, wo = x[observed], w[observed]
            sigma = budget.take(spec.name, shares["range"] * rho)
            c = noisy_hist(_bins(xo, RANGE_EDGES), wo, len(RANGE_EDGES) - 1, sigma, rng)
            if not _passes(c, sigma).any():
                # Too little budget to tell where the values are: an empty column, not a guess.
                warnings.append(f"{spec.name}: too little privacy budget to learn where its values lie, so it is "
                                "left empty; raise epsilon, give public bounds (params.dp_bounds) or drop it")
                self.edges, self.discrete = np.array([0.0, 1.0]), False
                self.probs, self.cum = np.array([1.0]), np.array([0.0, 1.0])
                self.p_missing = np.array([1.0])
                if iso:
                    self.params["iso_precision"] = {"10": 1.0}
                return
            a, b = _occupied(c, sigma)
            lo, hi = RANGE_EDGES[a], RANGE_EDGES[b + 1]
            edges = np.linspace(lo, hi, 17)
            sigma = budget.take(spec.name, shares["refine"] * rho)
            c = noisy_hist(_bins(np.clip(xo, lo, hi), edges), wo, 16, sigma, rng)
            if _passes(c, sigma).any():  # narrow only on clear signal, never on noise
                a, b = _occupied(c, sigma)
                lo, hi = edges[a], edges[b + 1]
        # As many bins as the noise allows: about 6 noise widths of people per bin. The
        # number of people (units) is public, so this choice costs nothing.
        sigma_hist = sigma_for(shares["hist"] * rho)
        n_bins = int(np.clip(w.sum() / (6 * sigma_hist), 2, BINS))
        span = math.ceil(hi) - math.floor(lo) + 1
        if spec.type in ("integer", "count") and span <= max(n_bins, 2) * 2:
            self.edges = np.arange(math.floor(lo), math.ceil(hi) + 2) - 0.5  # one bin per value
            self.discrete = True
        elif lo >= 0 and hi > 0 and hi / max(lo, hi * 1e-9) > 50 and spec.type != "date":  # skewed: log-spaced
            self.edges = np.concatenate([[lo], np.geomspace(max(lo, hi * 1e-6), hi, n_bins + 1)[1:]])
            self.discrete = False
        else:
            self.edges = np.linspace(lo, hi, n_bins + 1)
            self.discrete = False
        k = len(self.edges) - 1
        codes = np.where(observed, _bins(np.clip(np.nan_to_num(x), self.edges[0], self.edges[-1]), self.edges), k)
        c = np.clip(noisy_hist(codes, w, k + 1, budget.take(spec.name, shares["hist"] * rho), rng), 0, None)
        c[k] = _no_noise_missing(c[k], sigma_hist)
        total = c.sum()
        self.p_missing = np.array([c[k] / total if total > 0 else 0.0])
        p = c[:k]
        self.probs = p / p.sum() if p.sum() > 0 else np.full(k, 1 / k)
        self.cum = np.concatenate([[0.0], np.cumsum(self.probs)])
        if iso:  # how often each precision occurs ("2003", "2003-05", ...), noisily
            levels = np.array([4, 7, 10, 13, 16, 19])
            n = iso_lengths(s)
            codes = np.searchsorted(levels, n[n > 0])
            c = np.clip(noisy_hist(np.minimum(codes, 5), w[n > 0], 6, budget.take(spec.name, shares["iso"] * rho), rng), 0, None)
            if c.sum() <= 0:
                c = np.array([0, 0, 1.0, 0, 0, 0])
            self.params["iso_precision"] = {str(int(lv)): round(float(v / c.sum()), 4) for lv, v in zip(levels, c) if v > 0}

    def generate(self, u, rng, fidelity, missing):
        u = u[:, 0]
        if fidelity == "shape":
            x = self.edges[0] + u * (self.edges[-1] - self.edges[0])
            if self.discrete:
                x = np.round(x)
        else:
            i = np.clip(np.searchsorted(self.cum, u, side="right") - 1, 0, len(self.probs) - 1)
            if self.discrete:
                x = (self.edges[i] + self.edges[i + 1]) / 2
            else:
                frac = rng.random(len(u))
                x = self.edges[i] + frac * (self.edges[i + 1] - self.edges[i])
        x = x.astype(float)
        x[missing[:, 0]] = np.nan
        return x[:, None]

    def finalize(self, raw):
        return NumericModel.finalize(self, raw)


def _released(labels: pd.Series, w: np.ndarray, budget: Budget, rho: float, delta: float, max_rows: int,
              rng: np.random.Generator, name: str, public: list | None = None):
    """Noisy person-weighted counts of labels (and of missing values). Returns the released
    labels with their counts, the merged rest, and the missing share."""
    observed = labels.notna().to_numpy()
    values = labels.astype(object).where(labels.notna(), None)
    sigma = budget.take(name, rho)
    if public is not None:
        levels = np.asarray([str(v) for v in public], dtype=object)
        idx = pd.Index(levels).get_indexer(values.astype(str))
        other = observed & (idx < 0)
        codes = np.where(~observed, len(levels) + 1, np.where(other, len(levels), idx))
        c = noisy_hist(codes, w, len(levels) + 2, sigma, rng)
        counts, rest, miss = c[:len(levels)], _no_noise_missing(c[len(levels)], sigma), c[len(levels) + 1]
        keep = np.ones(len(levels), dtype=bool)
    else:
        codes, uniques = pd.factorize(values)
        levels = np.asarray(uniques, dtype=object)
        codes = np.where(codes < 0, len(levels), codes)
        c = noisy_hist(codes, w, len(levels) + 1, sigma, rng)
        counts, miss = c[:len(levels)], c[len(levels)]
        keep = counts > select_threshold(sigma, delta, max_rows)
        rest = counts[~keep].sum()
    return (levels[keep], np.clip(counts[keep], 0, None), max(float(rest), 0.0), _no_noise_missing(miss, sigma),
            int((~keep).sum()))


class DPCategoricalModel(CategoricalModel):
    joint = False

    def __init__(self, spec: ColumnSpec, s: pd.Series, w: np.ndarray, budget: Budget, rho: float, delta: float,
                 max_rows: int, rng: np.random.Generator, warnings: list[str]):
        self.columns = [spec.name]
        public = spec.params.get("dp_labels")
        levels, counts, rest, miss, hidden = _released(s, w, budget, rho, delta, max_rows, rng, spec.name, public)
        order = np.argsort(-counts, kind="stable")
        levels, counts = list(levels[order]), list(counts[order])
        if rest > 0 or not levels:
            levels.append(RARE_CATEGORY)
            counts.append(rest if rest > 0 else 1.0)
        if hidden:
            warnings.append(f"{spec.name}: {hidden} label(s) too rare to release under differential privacy, "
                            f"merged into {RARE_CATEGORY}")
        self.levels = np.asarray(levels, dtype=object)
        self.counts = np.asarray(counts, dtype=float)
        total = self.counts.sum() + miss
        self.p_missing = np.array([miss / total if total > 0 else 0.0])


class DPTextModel(TextModel):
    joint = False

    def __init__(self, spec: ColumnSpec, s: pd.Series, w: np.ndarray, budget: Budget, rho: float,
                 rng: np.random.Generator):
        self.columns = [spec.name]
        words = s.astype(object).map(lambda v: None if v is None or (isinstance(v, float) and np.isnan(v))
                                     else len(str(v).split()))
        observed = words.notna().to_numpy()
        k = np.clip(words.fillna(0).to_numpy(dtype=float), 1, MAX_WORDS).astype(int)
        codes = np.where(observed, k - 1, MAX_WORDS)
        c = np.clip(noisy_hist(codes, w, MAX_WORDS + 1, budget.take(spec.name, rho), rng), 0, None)
        c[MAX_WORDS] = _no_noise_missing(c[MAX_WORDS], sigma_for(rho))
        p = c[:MAX_WORDS]
        p = p / p.sum() if p.sum() > 0 else np.eye(MAX_WORDS)[4]
        total = c.sum()
        self.p_missing = np.array([c[MAX_WORDS] / total if total > 0 else 0.0])
        cdf = np.concatenate([[0.0], np.cumsum(p)])
        self.grid = np.interp(np.linspace(0, 1, GRID_SIZE), cdf, np.arange(MAX_WORDS + 1) + 0.5).clip(1, MAX_WORDS)
        self.max_words = int(np.ceil(self.grid.max()))


def id_shape(v) -> str:
    """The form of an ID with its letters and digits generalized: 01-701-1015 -> 99-999-9999."""
    return re.sub(r"[a-z]", "a", re.sub(r"[A-Z]", "A", re.sub(r"\d", "9", str(v))))


class DPIdModel(ColumnModel):
    """IDs: fresh, unique values in the ID shapes that enough people share."""

    joint = False

    def __init__(self, spec: ColumnSpec, s: pd.Series, w: np.ndarray, budget: Budget, rho: float, delta: float,
                 max_rows: int, rng: np.random.Generator):
        self.columns = [spec.name]
        shapes = s.astype(object).map(lambda v: None if v is None or (isinstance(v, float) and np.isnan(v)) else id_shape(v))
        levels, counts, _, miss, _ = _released(shapes, w, budget, rho, delta, max_rows, rng, spec.name)
        self.shapes = np.asarray(levels if len(levels) else [FALLBACK_ID_SHAPE], dtype=object)
        self.weights = np.asarray(counts if len(levels) else [1.0], dtype=float)
        total = self.weights.sum() + miss
        self.p_missing = np.array([miss / total if total > 0 else 0.0])

    def examples(self) -> np.ndarray:
        reps = np.maximum(1, np.round(100 * self.weights / max(self.weights.sum(), 1e-12))).astype(int)
        return np.repeat(self.shapes, reps)

    def generate(self, u, rng, fidelity, missing):
        out = fresh_ids(self.examples(), len(u), rng).astype(object)
        out[missing[:, 0]] = None
        return out[:, None]

    def finalize(self, raw):
        return {self.columns[0]: pd.Series(raw[:, 0])}


class UnitModel(ColumnModel):
    """The unit column (subject ID): drawn from the pool of fresh IDs shared by a set of
    tables, once per row where the real column is unique per row (DM), else at random."""

    joint = False

    def __init__(self, spec: ColumnSpec, pool: np.ndarray, unique: bool):
        self.columns = [spec.name]
        self.pool, self.unique = np.asarray(pool, dtype=object), unique
        self.p_missing = np.array([0.0])

    def generate(self, u, rng, fidelity, missing):
        n = len(u)
        if self.unique and n <= len(self.pool):
            out = self.pool[rng.permutation(len(self.pool))[:n]]
        else:
            out = self.pool[rng.integers(0, len(self.pool), n)]
        return out[:, None]

    def finalize(self, raw):
        return {self.columns[0]: pd.Series(raw[:, 0])}


def unit_pool(columns: list[pd.Series], rho: float, delta: float, rng: np.random.Generator) -> np.ndarray:
    """Fresh IDs, one per distinct unit (the number of units is treated as public), in ID
    shapes released from one noisy count per unit."""
    values = pd.unique(pd.concat([c.dropna().astype(str) for c in columns], ignore_index=True))
    shapes = pd.Series([id_shape(v) for v in values], dtype=object)
    sigma = sigma_for(rho)
    codes, uniques = pd.factorize(shapes)
    c = noisy_hist(codes, np.ones(len(codes)), len(uniques), sigma, rng) if len(uniques) else np.zeros(0)
    keep = c > select_threshold(sigma, delta, 1)
    examples = np.asarray(uniques, dtype=object)[keep] if keep.any() else np.array([FALLBACK_ID_SHAPE], dtype=object)
    weights = np.clip(c[keep], 1e-9, None) if keep.any() else np.array([1.0])
    reps = np.maximum(1, np.round(100 * weights / weights.sum())).astype(int)
    return fresh_ids(np.repeat(examples, reps), max(len(values), 1), rng)


# --- putting it together ---------------------------------------------------------------------

def prepare(config: PuppetConfig, warnings: list[str]) -> list[ColumnSpec]:
    """Specs as made under DP: keep, pseudonymize and generalize use real values, so those
    columns are synthesized instead. The unit column gets fresh IDs, the same in every
    table of a set."""
    unit = settings(config)["unit"]
    out = []
    for spec in config.columns:
        if spec.name == unit and spec.action != "drop":
            spec = ColumnSpec(spec.name, spec.type, "synthesize", spec.rename_to, dict(spec.params))
        elif spec.action in ("keep", "pseudonymize", "generalize") and spec.type not in ("empty",):
            warnings.append(f"{spec.name}: {spec.action} uses real values, which differential privacy doesn't "
                            "allow; synthesized instead")
            spec = ColumnSpec(spec.name, spec.type, "synthesize", spec.rename_to, dict(spec.params))
        out.append(spec)
    return out


def build_dp_models(df: pd.DataFrame, specs: list[ColumnSpec], config: PuppetConfig, warnings: list[str],
                    info: dict, pool: np.ndarray | None = None, tables: int = 1, secret_key: bytes = b"",
                    person: pd.Series | None = None) -> list[ColumnModel]:
    """`person`: who each row belongs to, for a table without the person column that is
    linked to people through another key (an admission ID, say)."""
    config = resolve(config, df)
    s = settings(config)
    rng = noise_rng(secret_key, config.seed, "table")
    rho, delta = split(config, tables)
    budget = Budget(rho, delta)
    unit = s["unit"] if s["unit"] in df.columns else None
    if person is not None and unit is None:
        df = df.assign(**{"\0person": person.to_numpy()})
        rows, w = unit_rows(df, "\0person", s["max_rows_per_unit"], rng)
    else:
        rows, w = unit_rows(df, unit, s["max_rows_per_unit"], rng)
    names = id_like_names([sp.output_name for sp in specs if sp.action != "drop"])
    if names:
        warnings.append(f"{len(names)} column names look like IDs ({', '.join(names[:3])}, ...): names are copied as they "
                        "are, outside the privacy guarantee. Rename them, or turn the table so they become rows")
    per_unit = s["max_rows_per_unit"] if unit or person is not None else 1  # how many labels one person can hold
    fit = df.iloc[rows].reset_index(drop=True)
    paid = [sp for sp in specs if not (sp.type == "empty" or (sp.name == unit and pool is not None))]
    selecting = [sp for sp in paid if sp.type in ("categorical", "id", "gene_id") or sp.name == unit]
    rho_col = rho / max(len(paid), 1)
    delta_col = delta / max(len(selecting), 1)
    models: list[ColumnModel] = []
    for spec in specs:
        col = fit[spec.name]
        if spec.type == "empty":
            models.append(EmptyModel(spec))
        elif spec.name == unit:
            if pool is None:
                pool = unit_pool([df[unit]], budget.take(spec.name, rho_col), delta_col, rng)
            models.append(UnitModel(spec, pool, bool(df[unit].dropna().is_unique)))
        elif spec.type in ("continuous", "integer", "count", "date"):
            models.append(DPNumericModel(spec, col, w, budget, rho_col, rng, warnings))
        elif spec.type == "categorical":
            models.append(DPCategoricalModel(spec, col, w, budget, rho_col, delta_col, per_unit, rng, warnings))
        elif spec.type == "text":
            models.append(DPTextModel(spec, col, w, budget, rho_col, rng))
        else:
            models.append(DPIdModel(spec, col, w, budget, rho_col, delta_col, per_unit, rng))
    spent = sum(budget.spent.values())
    label = s["unit_label"] or unit
    units = (int(person.nunique()) + int(person.isna().sum())) if person is not None and unit is None else \
        int(len(np.unique(df[unit].dropna()))) if unit else int(len(df))
    info["dp"] = {"epsilon": s["epsilon"], "delta": s["delta"], "unit": unit, "unit_label": label,
                  "max_rows_per_unit": s["max_rows_per_unit"],
                  "tables": tables, "table_epsilon": round(epsilon_for(rho, s["delta"] / 2), 4) if rho > 0 else 0.0,
                  "rho": rho, "rho_spent": spent, "columns": {k: round(v, 8) for k, v in budget.spent.items()},
                  "units": units}
    info.setdefault("dp_params", {})
    for m in models:
        if isinstance(m, DPNumericModel) and m.params:
            info["dp_params"][m.columns[0]] = m.params
    return models
