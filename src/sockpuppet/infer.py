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
# Personal details: always pseudonymized, even when one value repeats on every row
# (a GEO submitter's name and email would otherwise be copied as a "category").
PII_HINTS = {"email", "mail", "phone", "fax", "address", "contact", "surname", "firstname", "lastname",
             "fullname", "telephone", "mobile", "street", "zip", "postal", "postcode"}
EMAIL_RE = r"^[^@\s]+@[^@\s]+\.[A-Za-z]{2,}$"
PHONE_RE = r"^\+?[\d\s().\-]{7,}$"


# Words that end in "id" but aren't identifiers, for the SDTM-style rule below.
NOT_ID_WORDS = {"acid", "avoid", "covid", "fluid", "hybrid", "humid", "lipid", "liquid", "paid", "rapid", "solid",
                "steroid", "thyroid", "opioid", "valid", "void", "amyloid", "myeloid", "lymphoid", "colloid"}


PERSON_HINT = re.compile(r"subj|patient|person|particip|donor|individual|member|mrn|client|resident|enrollee|"
                         r"beneficiar|customer|employee|^(pid|ptid|pt_?id|sid|user_?id)$", re.I)


def is_person_name(name: str) -> bool:
    """A column name that says it identifies people: USUBJID, subject_id, PATIENT, donor..."""
    return bool(PERSON_HINT.search(str(name)))


def has_id_hint(name: str) -> bool:
    """An identifier-like name: a hint word (patient_id, SampleName) or a CDISC/SAS-style
    upper-case name ending in ID (SUBJID, SITEID, USUBJID, STUDYID)."""
    if name_tokens(name) & ID_HINTS:
        return True
    s = str(name)
    return bool(re.fullmatch(r"[A-Z0-9_]{0,10}[A-Z]ID", s)) and s.lower() not in NOT_ID_WORDS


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
    """A column as Arrow strings (typed columns, e.g. a puppet's, are cast to text)."""
    if isinstance(s.dtype, pd.StringDtype) or s.dtype == object:
        arr = pa.array(s, type=pa.string(), from_pandas=True)
    else:
        arr = pa.array(s, from_pandas=True).cast(pa.string())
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


SENTINELS = (-1, -9, -99, -999, -9999, 99, 999, 9999, 99999)


def detect_missing_codes(x: np.ndarray) -> list[str]:
    """Values that stand for "missing" in a numeric column (x: one column, NaN = missing).

    - 0 as "not measured": a pile of zeros cut off from the measurements, i.e. the
      smallest positive value is far above the usual spacing between values (Pima:
      insulin jumps from 0 to 14 while values are ~1 apart). True zero counts (0, 1, 2...)
      don't qualify.
    - Sentinels: -1, -9, -99... in an otherwise non-negative column, or 99, 999...
      far above every other value.
    A code must cover at least 0.5% of values. The puppet writes codes back, so a
    false positive only means the value is modeled separately, at its real rate.
    """
    x = x[~np.isnan(x)]
    if len(x) < 20:
        return []
    codes = []
    zero_share = np.mean(x == 0)
    positive = np.unique(x[x > 0])
    if zero_share >= 0.005 and len(positive) >= 10 and not (x < 0).any():
        typical_gap = np.median(np.diff(positive))
        if typical_gap > 0 and positive[0] >= 3 * typical_gap:
            codes.append("0")
    for sentinel in SENTINELS:
        hit = x == sentinel
        if hit.mean() < 0.005 or hit.all():
            continue
        others = x[~hit]
        if (sentinel < 0 and others.min() >= 0) or (sentinel > 0 and sentinel > 2 * np.quantile(others, 0.99)
                                                      and sentinel > others.max()):
            codes.append(str(sentinel))
    return codes


def _numeric_specs(names: list[str], values: np.ndarray, decimals: np.ndarray) -> list[ColumnSpec]:
    """Classify fully numeric columns, with the statistics computed for all at once."""
    # Missing-value codes first, so a column of glucose values with "0 = not measured"
    # is typed by its measurements, not as a count.
    candidates = np.flatnonzero(((values == 0).mean(axis=0) >= 0.005)
                                | np.isin(values, SENTINELS).any(axis=0))
    codes = {j: detect_missing_codes(values[:, j]) for j in candidates}
    codes = {j: c for j, c in codes.items() if c}
    if codes:
        values = values.copy()
        for j, c in codes.items():
            values[np.isin(values[:, j], [float(v) for v in c]), j] = np.nan
    xs = np.sort(values, axis=0)  # NaN last
    n_obs = (~np.isnan(values)).sum(axis=0)
    diffs = np.diff(xs, axis=0)
    in_range = np.arange(len(diffs))[:, None] < (n_obs - 1)[None, :]
    nunique = 1 + ((diffs != 0) & in_range).sum(axis=0)
    consecutive = np.where(in_range, diffs == 1, True).all(axis=0)
    # Integer if at most 1% of values have a fractional part: one stray 60.667
    # among whole-number ages, or "75.0"-style exports, shouldn't make a float column.
    fractional = (~np.isnan(values) & (np.mod(values, 1) != 0)).sum(axis=0)
    integral = fractional <= 0.01 * n_obs
    with np.errstate(all="ignore"):
        minimum = np.nanmin(np.where(np.isnan(values), np.inf, values), axis=0)
    has_zero = (values == 0).any(axis=0)
    # Code-like numbers: mostly distinct and all at least 5 digits (sample codes such as
    # 1000025 in a headerless file, where no name hint exists). Erring towards "id" means
    # pseudonymizing a measurement, which is the safe mistake.
    code_like = (nunique / np.maximum(n_obs, 1) >= 0.85) & (n_obs >= 20) & (minimum >= 10_000)
    specs = []
    for j, name in enumerate(names):
        n, uniq = n_obs[j], nunique[j] / max(n_obs[j], 1)
        id_hint = has_id_hint(name)
        gene_hint = bool(name_tokens(name) & GENE_HINTS)
        if name_tokens(name) & PII_HINTS:  # postal codes, phone numbers stored as numbers
            specs.append(_spec(name, "id"))
            continue
        if not integral[j]:
            specs.append(_spec(name, "continuous", decimals=int(decimals[j])))
        elif gene_hint and uniq >= 0.9:  # numeric gene identifiers (Entrez)
            specs.append(_spec(name, "gene_id"))
        elif ((id_hint and (uniq >= 0.9 or nunique[j] >= 50)) or (n >= 10 and uniq == 1 and consecutive[j])
              or code_like[j]):
            specs.append(_spec(name, "id"))
        elif nunique[j] <= 5 or (id_hint and n >= 10):  # numeric codes (site 701, 702...) are labels, not amounts
            specs.append(_spec(name, "categorical"))
        elif minimum[j] >= 0 and has_zero[j]:
            specs.append(_spec(name, "count"))
        else:
            specs.append(_spec(name, "integer"))
        if j in codes:
            specs[-1].params["missing_values"] = codes[j]
    return specs


# ISO 8601 with mixed precision, as SDTM --DTC columns hold it: "2003", "2003-05",
# "2003-05-14", "2003-05-14T09:30". Each value keeps its own precision; for modeling,
# the missing parts are filled with the middle of the period.
ISO8601 = "ISO8601"
ISO_RE = r"^\d{4}(-\d{2}(-\d{2}(T\d{2}(:\d{2}(:\d{2}(\.\d+)?)?)?(Z|[+-]\d{2}(:?\d{2})?)?)?)?)?$"
ISO_PART = r"^\d{4}(?:-\d{2}(?:-\d{2}(?:T\d{2}(?::\d{2}(?::\d{2})?)?)?)?)?"  # the part kept: fractions and time zones are dropped
ISO_FILL = {4: "-07-02T00:00:00", 7: "-15T00:00:00", 10: "T00:00:00", 13: ":00:00", 16: ":00", 19: ""}


def iso_lengths(s: pd.Series) -> np.ndarray:
    """Precision of each ISO 8601 value as the length of its date-time part (4, 7, 10, 13,
    16 or 19; fractions of a second and time zones don't count); 0 if missing or not ISO."""
    arr = pa.array(s, type=pa.string(), from_pandas=True)
    part = pc.struct_field(pc.extract_regex(arr, f"(?P<p>{ISO_PART[1:]})"), "p") if len(arr) else arr
    n = np.asarray(pc.utf8_length(part).to_numpy(zero_copy_only=False), dtype=float)
    return np.nan_to_num(n).astype(int)


def to_datetime(s: pd.Series, fmt: str | None) -> pd.Series:
    arr = pa.array(s, type=pa.string(), from_pandas=True)
    if fmt == ISO8601:
        lengths = iso_lengths(s)
        lookup = np.array([ISO_FILL.get(n, "") for n in range(20)], dtype=object)
        fill = pa.array(lookup[np.minimum(lengths, 19)], pa.string())
        part = pc.struct_field(pc.extract_regex(arr, f"(?P<p>{ISO_PART[1:]})"), "p") if len(arr) else arr
        full = pc.binary_join_element_wise(part, fill, "")
        ts = pc.strptime(full, format="%Y-%m-%dT%H:%M:%S", unit="s", error_is_null=True)
        return pd.Series(ts.to_numpy(zero_copy_only=False), index=s.index).astype("datetime64[s]")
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
    iso = vals.str.match(ISO_RE)
    if iso.mean() >= 0.99 and (vals.str.len() >= 7).any() and to_datetime(vals[iso], ISO8601).notna().mean() >= 0.99:
        return ISO8601  # mixed precision, or date-times without seconds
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
    id_hint = has_id_hint(name)
    n = int(s.notna().sum())
    vals = s.dropna().astype(STRING)
    nunique = vals.nunique()
    uniq = nunique / n
    if tokens & PII_HINTS or vals.str.match(EMAIL_RE).mean() >= 0.8:
        return _spec(name, "id")

    if vals.str.match(ENSEMBL_RE).mean() >= 0.9:
        return _spec(name, "gene_id")
    if tokens & GENE_HINTS and uniq >= 0.5 and vals.str.match(GENE_SYMBOL_RE).mean() >= 0.9:
        return _spec(name, "gene_id")

    date_format = detect_date_format(vals)
    if date_format == ISO8601:  # keep how often each precision occurs (year only, year-month, date, date-time)
        n = iso_lengths(vals)
        levels, counts = np.unique(n[n > 0], return_counts=True)
        precision = {str(int(k)): round(float(c / counts.sum()), 4) for k, c in zip(levels, counts)}
        return _spec(name, "date", date_format=ISO8601, iso_precision=precision)
    if date_format:
        return _spec(name, "date", date_format=date_format)
    if vals.str.match(PHONE_RE).mean() >= 0.8 and vals.str.count(r"\d").mean() >= 7:  # after dates: 24.04.2021 isn't a phone
        return _spec(name, "id")

    mean_words = vals.str.split().str.len().mean()
    mean_len = vals.str.len().mean()
    # Long strings that repeat ("Adelie Penguin (Pygoscelis adeliae)", canned
    # comments) are categories; free text is long *and* mostly distinct.
    repetitive = nunique <= 20 or uniq < 0.2
    if not repetitive and (mean_words >= 4 or (mean_len >= 40 and uniq >= 0.5)):
        return _spec(name, "text")
    # Repeated-measures IDs (each patient at several visits) repeat, so uniqueness alone
    # misses them; typed as categories they would put real IDs in the puppet.
    if (n >= 10 and uniq >= 0.9) or (id_hint and (uniq >= 0.5 or nunique >= 50)):
        return _spec(name, "id")
    return _spec(name, "categorical")


def detect_layout(df: pd.DataFrame, specs: list[ColumnSpec]) -> dict:
    """Is this an ordinary table or a numeric matrix, and which axis holds features?

    Returns {"kind": "table"} or {"kind": "matrix", "features_axis": "rows"|"columns",
    "reason": ...}. "features_axis": "rows" means e.g. genes x samples.
    """
    rest = specs[1:]
    # Gene IDs in the first column and only numbers after it: a matrix even with a few samples.
    if len(rest) >= 3 and specs[0].type == "gene_id" and all(s.type in NUMERIC_TYPES or s.type == "categorical" for s in rest) \
            and np.mean([s.type in NUMERIC_TYPES for s in rest]) >= 0.6:
        return {"kind": "matrix", "features_axis": "rows", "reason": "first column holds gene identifiers"}
    if len(specs) < 10:
        return {"kind": "table"}
    # Gene-shaped headers decide first: lowly expressed genes (counts 0-4) look
    # categorical, so a numeric-share rule alone would miss samples x genes files.
    header = pd.Series([s.name for s in specs], dtype=str)
    header_is_genes = (
        header.str.match(ENSEMBL_RE).mean() >= 0.9
        or (len(header) >= 50 and header.str.match(GENE_SYMBOL_RE).mean() >= 0.95
            and len(df) < len(header))
    )
    if header_is_genes:
        return {"kind": "matrix", "features_axis": "columns", "reason": "column headers are gene identifiers"}
    numeric_frac = np.mean([s.type in NUMERIC_TYPES for s in rest])
    if numeric_frac < 0.9:
        return {"kind": "table"}
    first = specs[0]
    first_vals = df[first.name].dropna().astype(STRING)
    first_is_genes = first.type == "gene_id" or (
        first.type == "id" and len(first_vals) > 0
        and first_vals.str.match(GENE_SYMBOL_RE).mean() >= 0.9
        and len(df) > len(rest)
    )
    if first_is_genes:
        return {"kind": "matrix", "features_axis": "rows", "reason": "first column holds gene identifiers"}
    if len(rest) < 50:  # a handful of numeric columns is an ordinary table
        return {"kind": "table"}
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
    if layout["kind"] == "matrix" and layout["features_axis"] == "rows":
        if specs[0].type == "id":
            # Gene symbols in the first column of a genes x samples matrix look like IDs.
            specs[0] = _spec(specs[0].name, "gene_id")
        # Rows are genes, not people: their extremes are biology (highly expressed
        # genes), not outlier individuals, so don't clip them.
        for spec in specs:
            if spec.type in NUMERIC_TYPES:
                spec.params["bounds_quantiles"] = [0.0, 1.0]
    return specs, layout
