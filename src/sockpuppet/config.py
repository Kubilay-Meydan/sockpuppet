"""The per-column action schema. This JSON config is what a UI will edit."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

COLUMN_TYPES = (
    "continuous",
    "integer",
    "count",
    "categorical",
    "date",
    "id",
    "text",
    "gene_id",
    "empty",
)
NUMERIC_TYPES = ("continuous", "integer", "count")
ACTIONS = ("keep", "synthesize", "pseudonymize", "generalize", "drop")
FIDELITY_LEVELS = ("shape", "marginals", "joint")

DEFAULT_ACTIONS = {
    "continuous": "synthesize",
    "integer": "synthesize",
    "count": "synthesize",
    "categorical": "synthesize",
    "date": "synthesize",
    "id": "pseudonymize",
    "text": "synthesize",
    # Gene symbols are generally not sensitive, and pipelines need them verbatim.
    "gene_id": "keep",
    "empty": "keep",
}

# Which actions make sense for which column types.
ALLOWED_ACTIONS = {
    t: {"keep", "synthesize", "drop"}
    | ({"generalize"} if t in NUMERIC_TYPES or t == "date" else set())
    | ({"pseudonymize"} if t in ("id", "categorical", "text", "gene_id") else set())
    for t in COLUMN_TYPES
}


class ConfigError(ValueError):
    pass


@dataclass
class ColumnSpec:
    name: str
    type: str
    action: str
    rename_to: str | None = None
    # Type-specific settings, e.g. decimals, date_format, n_bins, rare_threshold.
    params: dict = field(default_factory=dict)

    @property
    def output_name(self) -> str:
        return self.rename_to or self.name


@dataclass
class PuppetConfig:
    columns: list[ColumnSpec]
    fidelity: str = "marginals"
    seed: int = 0
    n_rows: int | None = None
    # Category levels seen fewer times than this are merged into RARE_CATEGORY.
    rare_category_threshold: int = 3
    # Shuffle real-derived columns (keep/pseudonymize/generalize) independently,
    # so they never line up into real records.
    shuffle_real_columns: bool = True
    # "joint" only: rows sampled to fit the copula, and the factor rank used
    # once there are too many columns for a full correlation matrix.
    fit_rows: int = 100_000
    copula_rank: int = 50
    # Omics matrices (see omics.py): None for ordinary tables.
    matrix: dict | None = None
    # Differential privacy (see dp.py), e.g. {"epsilon": 1.0, "delta": 1e-6, "unit": "USUBJID",
    # "max_rows_per_unit": 100}; None for none.
    dp: dict | None = None
    version: int = 1

    def column(self, name: str) -> ColumnSpec:
        for spec in self.columns:
            if spec.name == name:
                return spec
        raise KeyError(name)

    def validate(self, data_columns=None) -> None:
        if self.fidelity not in FIDELITY_LEVELS:
            raise ConfigError(f"fidelity must be one of {FIDELITY_LEVELS}, got {self.fidelity!r}")
        if self.n_rows is not None and self.n_rows < 1:
            raise ConfigError("n_rows must be positive")
        if self.dp:
            from .dp import validate as validate_dp

            validate_dp(self, data_columns)
        seen_out = set()
        for spec in self.columns:
            if spec.type not in COLUMN_TYPES:
                raise ConfigError(f"column {spec.name!r}: unknown type {spec.type!r}")
            if spec.action not in ACTIONS:
                raise ConfigError(f"column {spec.name!r}: unknown action {spec.action!r}")
            if spec.action not in ALLOWED_ACTIONS[spec.type]:
                raise ConfigError(
                    f"column {spec.name!r}: action {spec.action!r} is not available for "
                    f"type {spec.type!r} (allowed: {sorted(ALLOWED_ACTIONS[spec.type])})"
                )
            if spec.action == "drop":
                continue
            if spec.output_name in seen_out:
                raise ConfigError(f"two columns would be named {spec.output_name!r} in the puppet")
            seen_out.add(spec.output_name)
        if data_columns is not None:
            names = [s.name for s in self.columns]
            data_set, name_set = set(data_columns), set(names)
            missing = [c for c in names if c not in data_set]
            if missing:
                raise ConfigError(f"config refers to columns not in the data: {missing}")
            unconfigured = [c for c in data_columns if c not in name_set]
            if unconfigured:
                raise ConfigError(f"data has columns the config does not cover: {unconfigured}")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> PuppetConfig:
        d = dict(d)
        d["columns"] = [ColumnSpec(**c) for c in d["columns"]]
        return cls(**d)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n")

    @classmethod
    def load(cls, path: str | Path) -> PuppetConfig:
        return cls.from_dict(json.loads(Path(path).read_text()))
