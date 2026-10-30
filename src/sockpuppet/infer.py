"""Column type inference and table layout detection."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

from .config import DEFAULT_ACTIONS, NUMERIC_TYPES, ColumnSpec

STRING = pd.StringDtype("pyarrow")

ENSEMBL_RE = r"^ENS[A-Z]*[GTP]\d{11}(\.\d+)?$"
GENE_SYMBOL_RE = r"^[A-Za-z][A-Za-z0-9.\-]{0,19}$"

# Tried in order; day-first comes before month-first on purpose (European data).
DATE_FORMATS = [
    "%Y-%m-%d",
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%dT%H:%M:%S",
    "%Y-%m-%d %H:%M",
    "%d.%m.%Y",
    "%d.%m.%Y %H:%M",
    "%d/%m/%Y",
    "%m/%d/%Y",
    "%Y/%m/%d",
    "%d-%m-%Y",
]

ID_HINTS = {
    "id", "ids", "uuid", "guid", "mrn", "barcode", "accession", "ssn", "ahv",
    "email", "mail", "name", "patient", "subject", "donor", "participant",
    "sample", "record",
}
GENE_HINTS = {"gene", "genes", "symbol", "ensembl", "hgnc", "entrez", "geneid"}


def name_tokens(name: str) -> set[str]:
    spaced = re.sub(r"([a-z])([A-Z])", r"\1 \2", str(name))
    return {t.lower() for t in re.split(r"[^A-Za-z0-9]+", spaced) if t}


def to_float(s: pd.Series) -> tuple[np.ndarray, int]:
    """Parse text to float (NaN for missing). Returns the values and the number of
    non-missing cells that were not numbers (also NaN)."""
    values, bad, _ = parse_numeric_block(s.to_frame(), [s.name], with_decimals=False)
    return values[:, 0], int(bad[0])


NUMBER_RE = r"^[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?$"


def _arrow(s: pd.Series) -> pa.Array:
    arr = pa.array(s, type=pa.string(), from_pandas=True)
    return arr.combine_chunks() if isinstance(arr, pa.ChunkedArray) else arr


def parse_numeric_block(frame: pd.DataFrame, names: list[str],
                        with_decimals: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Parse many text columns as numbers in one Arrow pass.

    Returns (values, bad, decimals): values is rows x columns (NaN where missing
    or not a number), bad counts non-numeric cells per column, decimals is the
    most decimal places written per column (zeros unless `with_decimals`).
    """
    n, k = len(frame), len(names)
    if k == 0:
        return np.empty((n, 0)), np.zeros(0, int), np.zeros(0, int)
    big = pa.concat_arrays([_arrow(frame[c]) for c in names])
    present = big.is_valid().to_numpy(zero_copy_only=False)
    try:  # fast path: every cell parses
        values = pc.cast(big, pa.float64()).to_numpy(zero_copy_only=False)
        clean = big
    except pa.ArrowInvalid:
        is_number = pc.fill_null(pc.match_substring_regex(big, NUMBER_RE), False)
        clean = pc.if_else(is_number, big, pa.scalar(None, pa.string()))
        values = pc.cast(clean, pa.float64()).to_numpy(zero_copy_only=False)
    # "inf"/"nan" spellings parse but are not data; count them as non-numbers.
    values = np.where(np.isfinite(values), values, np.nan)
    bad = (present & np.isnan(values)).reshape(k, n).sum(axis=1)
    values = values.reshape(k, n).T
    decimals = np.zeros(k, dtype=int)
    if with_decimals:
        dot = pc.find_substring(clean, ".")
        after = pc.if_else(pc.less(dot, 0), 0, pc.subtract(pc.subtract(pc.utf8_length(clean), dot), 1))
        after = pc.if_else(pc.match_substring(clean, "e", ignore_case=True), 0, after)
        decimals = np.minimum(pc.fill_null(after, 0).to_numpy(zero_copy_only=False).reshape(k, n).max(axis=1), 6)
    return values, bad, decimals


def _numeric_specs(names: list[str], values: np.ndarray, decimals: np.ndarray) -> list[ColumnSpec]:
    """Classify fully numeric columns, with the statistics computed for all at once."""
    xs = np.sort(values, axis=0)  # NaN last
    n_obs = (~np.isnan(values)).sum(axis=0)
    diffs = np.diff(xs, axis=0)
    in_range = np.arange(len(diffs))[:, None] < (n_obs - 1)[None, :]
    nunique = 1 + ((diffs != 0) & in_range).sum(axis=0)
    consecutive = np.where(in_range, diffs == 1, True).all(axis=0)
    integral = np.where(np.isnan(values), 0, np.mod(values, 1) == 0).all(axis=0) & (decimals == 0)
    with np.errstate(all="ignore"):
        minimum = np.nanmin(np.where(np.isnan(values), np.inf, values), axis=0)
    has_zero = (values == 0).any(axis=0)
    specs = []
    for j, name in enumerate(names):
        n, uniq = n_obs[j], nunique[j] / max(n_obs[j], 1)
        id_hint = bool(name_tokens(name) & ID_HINTS)
        if not integral[j]:
            specs.append(_spec(name, "continuous", decimals=int(decimals[j])))
        elif (id_hint and uniq >= 0.9) or (n >= 10 and uniq == 1 and consecutive[j]):
            specs.append(_spec(name, "id"))
        elif nunique[j] <= 5:
            specs.append(_spec(name, "categorical"))
        elif minimum[j] >= 0 and has_zero[j]:
            specs.append(_spec(name, "count"))
        else:
            specs.append(_spec(name, "integer"))
    return specs


def to_datetime(s: pd.Series, fmt: str | None) -> pd.Series:
    arr = pa.array(s, type=pa.string(), from_pandas=True)
    if fmt:
        ts = pc.strptime(arr, format=fmt, unit="s", error_is_null=True)
        return pd.Series(ts.to_numpy(zero_copy_only=False), index=s.index).astype("datetime64[s]")
    return pd.to_datetime(s.astype(object), errors="coerce")


def detect_date_format(vals: pd.Series) -> str | None:
    if not vals.str.contains(r"\d").all():
        return None
    sample = vals.drop_duplicates().head(500)
    for fmt in DATE_FORMATS:
        if to_datetime(sample, fmt).notna().all():
            if to_datetime(vals, fmt).notna().mean() >= 0.99:
                return fmt
    return None


def _spec(name: str, type_: str, **params) -> ColumnSpec:
    return ColumnSpec(name=name, type=type_, action=DEFAULT_ACTIONS[type_], params=params)


def infer_column(s: pd.Series) -> ColumnSpec:
    """Infer from a column (or a row sample of it)."""
    return infer_columns(s.to_frame())[0]


def infer_columns(frame: pd.DataFrame) -> list[ColumnSpec]:
    names = [str(c) for c in frame.columns]
    values, bad, decimals = parse_numeric_block(frame, list(frame.columns))
    n_obs = frame.notna().sum(axis=0).to_numpy()
    numeric = (bad == 0) & (n_obs > 0)
    num_specs = iter(_numeric_specs([n for n, ok in zip(names, numeric) if ok], values[:, numeric], decimals[numeric]))
    specs = []
    for j, name in enumerate(names):
        if n_obs[j] == 0:
            specs.append(_spec(name, "empty"))
        elif numeric[j]:
            specs.append(next(num_specs))
        else:
            specs.append(_infer_text(frame.iloc[:, j], name))
    return specs


def _infer_text(s: pd.Series, name: str) -> ColumnSpec:
    """Columns that are not all numbers: gene IDs, dates, text, IDs, categories."""
    tokens = name_tokens(name)
    id_hint = bool(tokens & ID_HINTS)
    n = int(s.notna().sum())
    vals = s.dropna().astype(STRING)
    nunique = vals.nunique()
    uniq = nunique / n

    if vals.str.match(ENSEMBL_RE).mean() >= 0.9:
        return _spec(name, "gene_id")
    if tokens & GENE_HINTS and uniq >= 0.5 and vals.str.match(GENE_SYMBOL_RE).mean() >= 0.9:
        return _spec(name, "gene_id")

    date_format = detect_date_format(vals)
    if date_format:
        return _spec(name, "date", date_format=date_format)

    mean_words = vals.str.split().str.len().mean()
    mean_len = vals.str.len().mean()
    if mean_words >= 4 or (mean_len >= 40 and uniq >= 0.5):
        return _spec(name, "text")
    if (n >= 10 and uniq >= 0.9) or (id_hint and uniq >= 0.5):
        return _spec(name, "id")
    return _spec(name, "categorical")


def detect_layout(df: pd.DataFrame, specs: list[ColumnSpec]) -> dict:
    """Is this an ordinary table or a numeric matrix, and which axis holds features?

    Returns {"kind": "table"} or {"kind": "matrix", "features_axis": "rows"|"columns",
    "reason": ...}. "features_axis": "rows" means e.g. genes x samples.
    """
    if len(specs) < 10:
        return {"kind": "table"}
    rest = specs[1:]
    numeric_frac = np.mean([s.type in NUMERIC_TYPES for s in rest])
    if numeric_frac < 0.9:
        return {"kind": "table"}

    header = pd.Series([s.name for s in rest], dtype=str)
    header_is_genes = (
        header.str.match(ENSEMBL_RE).mean() >= 0.9
        or (len(header) >= 50 and header.str.match(GENE_SYMBOL_RE).mean() >= 0.95
            and len(df) < len(header))
    )
    first = specs[0]
    first_vals = df[first.name].dropna().astype(STRING)
    first_is_genes = first.type == "gene_id" or (
        first.type == "id" and len(first_vals) > 0
        and first_vals.str.match(GENE_SYMBOL_RE).mean() >= 0.9
        and len(df) > len(rest)
    )
    if first_is_genes:
        return {"kind": "matrix", "features_axis": "rows", "reason": "first column holds gene identifiers"}
    if header_is_genes:
        return {"kind": "matrix", "features_axis": "columns", "reason": "column headers are gene identifiers"}
    axis = "rows" if len(df) > len(rest) else "columns"
    return {"kind": "matrix", "features_axis": axis, "reason": "numeric matrix; longer axis assumed to be features"}


def infer_table(df: pd.DataFrame, sample_rows: int = 20_000, seed: int = 0) -> tuple[list[ColumnSpec], dict]:
    """Infer every column's type from a random sample of rows (types, not
    statistics, so a sample is enough). Values that turn out not to fit the
    type in the full data are treated as missing, with a warning, when the
    puppet is made."""
    sample = df.sample(sample_rows, random_state=seed) if len(df) > sample_rows else df
    specs = infer_columns(sample)
    layout = detect_layout(df, specs)
    if layout["kind"] == "matrix" and layout["features_axis"] == "rows" and specs[0].type == "id":
        # Gene symbols in the first column of a genes x samples matrix look like IDs.
        specs[0] = _spec(specs[0].name, "gene_id")
    return specs, layout
