"""Turn a real table plus a config into a puppet and its un-puppet mapping."""

from __future__ import annotations

import zlib
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
from scipy.special import ndtr

from .config import ColumnSpec, PuppetConfig
from .copula import GaussianCopula
from .infer import infer_table
from .models import build_models, interval_means, interval_sd, parse_values
from .pseudonym import Pseudonymizer, fresh_ids

# Upper bounds on cells held at once: by the copula (fit sample and sample
# chunks), and by one block of numeric columns while fitting and sampling.
COPULA_CELLS = 20_000_000
BLOCK_CELLS = 20_000_000


@dataclass
class PuppetResult:
    puppet: pd.DataFrame
    # Output column name -> spec, used to format the puppet like the source.
    output_specs: dict[str, ColumnSpec]
    # Puppet -> real. Secret: stays local, never ships with the puppet.
    mapping: dict
    warnings: list[str] = field(default_factory=list)
    info: dict = field(default_factory=dict)


def default_config(df: pd.DataFrame, fidelity: str = "marginals", seed: int = 0) -> tuple[PuppetConfig, dict]:
    specs, layout = infer_table(df, seed=seed)
    return PuppetConfig(columns=specs, fidelity=fidelity, seed=seed), layout


def column_rng(seed: int, name: str) -> np.random.Generator:
    # Keyed by name (a model's first column), not position.
    return np.random.default_rng([seed, zlib.crc32(name.encode())])


def _nice(v: float, decimals: int) -> str:
    return f"{v:.{decimals}f}"


def generalize(s: pd.Series, spec: ColumnSpec, reference: pd.Series | None = None) -> pd.Series:
    """Coarsen real values: numbers into quantile bins, dates into years or months.
    Bin edges come from `reference` when given (default: `s` itself)."""
    values = parse_values(s, spec)
    if spec.type == "date":
        fmt = {"year": "%Y", "month": "%Y-%m"}[spec.params.get("granularity", "year")]
        return values.dt.strftime(fmt).astype(object).where(values.notna(), None)

    x = values.astype(float)
    ref = x if reference is None else parse_values(reference, spec).astype(float)
    n_bins = int(spec.params.get("n_bins", 5))
    decimals = spec.params.get("decimals", 0)
    inner = np.unique(np.quantile(ref.dropna(), np.linspace(0, 1, n_bins + 1)[1:-1]))
    inner = np.unique(np.round(inner, decimals))
    if len(inner) == 0:
        return pd.Series(["all"] * len(x), dtype=object).where(x.notna().to_numpy(), None)
    # Open-ended outer bins, so the real min and max are not revealed.
    labels = [f"< {_nice(inner[0], decimals)}"]
    labels += [f"[{_nice(a, decimals)}, {_nice(b, decimals)})" for a, b in zip(inner[:-1], inner[1:])]
    labels += [f">= {_nice(inner[-1], decimals)}"]
    idx = np.searchsorted(inner, x.fillna(0).to_numpy(), side="right")
    out = pd.Series(np.array(labels, dtype=object)[idx], dtype=object)
    return out.where(x.notna().to_numpy(), None)


def _fit_length(values: pd.Series, n: int, rng: np.random.Generator, shuffle: bool, refill) -> pd.Series:
    v = values.reset_index(drop=True)
    if shuffle:
        v = v.iloc[rng.permutation(len(v))].reset_index(drop=True)
    if n <= len(v):
        return v.iloc[:n].reset_index(drop=True)
    return pd.concat([v, pd.Series(refill(n - len(v)))], ignore_index=True)


def _fresh_ids_avoiding(examples, k: int, rng, taken: np.ndarray) -> np.ndarray:
    """k new IDs that clash with none of `taken` (the column's pseudonyms)."""
    out = np.empty(0, dtype=object)
    for _ in range(20):
        extra = fresh_ids(examples, k - len(out) + 16, rng)
        extra = extra[~np.isin(extra, taken) & ~np.isin(extra, out)]
        out = np.concatenate([out, pd.unique(extra)])[:k]
        if len(out) == k:
            break
    return out


def pseudonymize(s: pd.Series, secret_key: bytes, namespace: str = "") -> pd.Series:
    codes, uniques = pd.factorize(s)
    fakes = pa.array(Pseudonymizer(secret_key, namespace).fake_many(np.asarray(uniques, dtype=object)),
                     pa.string())
    out = pc.take(fakes, pa.array(codes, mask=codes < 0)) if len(fakes) else pa.nulls(len(s), pa.string())
    return pd.Series(pd.arrays.ArrowStringArray(out), index=s.index)


def _synthesize(df: pd.DataFrame, specs: list[ColumnSpec], config: PuppetConfig, n: int,
                warnings: list[str], info: dict) -> dict[str, pd.Series]:
    models = build_models(df, specs, config.rare_category_threshold, config.seed, warnings, BLOCK_CELLS)
    rngs = [column_rng(config.seed, m.columns[0]) for m in models]
    raw: dict[int, np.ndarray] = {}

    joint = [i for i, m in enumerate(models) if m.joint] if config.fidelity == "joint" else []
    if sum(len(models[i].columns) for i in joint) >= 2:
        # Copula dimensions: every joint column's value, then one missingness
        # indicator per joint column that has missing values.
        offsets, dims = {}, 0
        for i in joint:
            offsets[i] = dims
            dims += len(models[i].columns)
        indicators = [(i, j) for i in joint for j in np.flatnonzero(models[i].p_missing > 0)]
        n_values, dims = dims, dims + len(indicators)

        fit_rng = column_rng(config.seed, "__copula_fit__")
        m = min(len(df), config.fit_rows, max(1000, COPULA_CELLS // dims))
        rows = np.sort(fit_rng.choice(len(df), m, replace=False)) if m < len(df) else np.arange(len(df))
        fit_frame = df.iloc[rows] if m < len(df) else df
        scores = [models[i].scores(fit_frame, fit_rng) for i in joint]
        attenuation = [models[i].attenuation() for i in joint]
        if indicators:
            # Each indicator is a two-level category: missing (bottom q) or present.
            is_missing = np.column_stack([fit_frame[models[i].columns[j]].isna().to_numpy() for i, j in indicators])
            for col, q in enumerate(is_missing.mean(axis=0)):
                edges = np.array([0.0, q, 1.0])
                means = ndtr(interval_means(edges))
                scores.append(np.where(is_missing[:, col], means[0], means[1])[:, None])
                attenuation.append(np.array([interval_sd(edges)]))
        copula = GaussianCopula.fit(np.column_stack(scores), fit_rng, rank=config.copula_rank,
                                    attenuation=np.concatenate(attenuation))
        info["copula"] = {"kind": copula.kind, "columns": n_values, "fit_rows": int(m)}

        sample_rng = column_rng(config.seed, "__copula__")
        chunk = max(1000, COPULA_CELLS // dims)
        parts: dict[int, list] = {i: [] for i in joint}
        for start in range(0, n, chunk):
            uc = copula.sample(min(chunk, n - start), sample_rng)
            for i in joint:
                k = len(models[i].columns)
                miss = np.zeros((len(uc), k), dtype=bool)
                for d, (ii, j) in enumerate(indicators):
                    if ii == i:
                        miss[:, j] = uc[:, n_values + d] < models[i].p_missing[j]
                u = uc[:, offsets[i]:offsets[i] + k]
                parts[i].append(models[i].generate(u, rngs[i], config.fidelity, miss))
        raw = {i: np.concatenate(p) for i, p in parts.items()}

    out: dict[str, pd.Series] = {}
    for i, model in enumerate(models):
        if i not in raw:
            rng, k = rngs[i], len(model.columns)
            miss = rng.random((n, k)) < model.p_missing
            raw[i] = model.generate(rng.random((n, k)), rng, config.fidelity, miss)
        out.update(model.finalize(raw.pop(i)))
    return out


def make_puppet(df: pd.DataFrame, config: PuppetConfig, secret_key: bytes) -> PuppetResult:
    config.validate(df.columns)
    n = config.n_rows or len(df)
    warnings: list[str] = []
    info: dict = {"rows": n, "fidelity": config.fidelity}
    synth_specs = [s for s in config.columns if s.action == "synthesize"]
    numeric = sum(s.type in ("continuous", "integer", "count") for s in synth_specs)
    if numeric > len(df) and len(df) < 1000:
        warnings.append(
            f"wide matrix ({len(df)} rows, {numeric} numeric columns): with far more columns than rows, "
            "per-column distributions remember individual rows, and the holdout test usually shows "
            "membership leakage. Check the report; the omics engine is meant to fix this."
        )
    synthesized = _synthesize(df, synth_specs, config, n, warnings, info)

    columns: dict[str, pd.Series] = {}
    output_specs: dict[str, ColumnSpec] = {}
    mapping: dict = {"columns": {}, "pseudonymized": {}}
    for spec in config.columns:
        if spec.action == "drop":
            continue
        s = df[spec.name]
        if spec.action == "synthesize":
            columns[spec.output_name] = synthesized.pop(spec.name)
            output_specs[spec.output_name] = spec
            if spec.output_name != spec.name:
                mapping["columns"][spec.output_name] = spec.name
            continue
        rng = column_rng(config.seed, spec.name)
        if spec.action == "keep":
            typed = parse_values(s, spec, warnings)
            col = _fit_length(typed, n, rng, config.shuffle_real_columns,
                              lambda k: typed.iloc[rng.integers(0, len(typed), k)])
            if spec.type not in ("gene_id", "empty"):
                warnings.append(f"{spec.name}: kept verbatim, the puppet contains real values")
        elif spec.action == "pseudonymize":
            namespace = spec.params.get("namespace", "")
            fake = pseudonymize(s, secret_key, namespace)
            if spec.type == "id":  # extra rows get fresh IDs that clash with no pseudonym
                taken = fake.dropna().to_numpy(dtype=object)
                examples = s.dropna().head(10_000).to_numpy(dtype=object)
                refill = lambda k: _fresh_ids_avoiding(examples, k, rng, taken)  # noqa: E731
            else:
                refill = lambda k: fake.iloc[rng.integers(0, len(fake), k)].to_numpy()  # noqa: E731
            col = _fit_length(fake, n, rng, config.shuffle_real_columns, refill)
            # Reversible with the secret key; no table of real values is stored.
            mapping["pseudonymized"][spec.output_name] = {"column": spec.name, "namespace": namespace}
        else:  # generalize
            coarse = generalize(s, spec)
            col = _fit_length(coarse, n, rng, config.shuffle_real_columns,
                              lambda k: coarse.iloc[rng.integers(0, len(coarse), k)])
            spec = ColumnSpec(spec.name, "categorical", spec.action, spec.rename_to, {})

        columns[spec.output_name] = col.reset_index(drop=True)
        output_specs[spec.output_name] = spec
        if spec.output_name != spec.name:
            mapping["columns"][spec.output_name] = spec.name

    return PuppetResult(pd.DataFrame(columns), output_specs, mapping, warnings, info)
