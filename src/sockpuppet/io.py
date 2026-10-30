"""Reading and writing tables (CSV, TSV, XLSX, Parquet).

Everything is read as text so type inference sees the values exactly as
written (leading zeros in IDs, decimal places, date formats). Text formats go
through Arrow's multi-threaded CSV reader and writer; columns come back as
Arrow-backed pandas strings, which are compact and fast to process.
"""

from __future__ import annotations

import csv
import gzip
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

from .config import ColumnSpec

NA_VALUES = ["", "NA", "N/A", "n/a", "NaN", "nan", "null", "NULL", "None", "#N/A"]
STRING = pd.StringDtype("pyarrow")
XLSX_MAX_ROWS = 1_048_575

FORMATS = {
    ".csv": "csv",
    ".tsv": "tsv",
    ".tab": "tsv",
    ".txt": "txt",
    ".xlsx": "xlsx",
    ".parquet": "parquet",
    ".pq": "parquet",
}


def detect_format(path: str | Path) -> str:
    suffixes = [s.lower() for s in Path(path).suffixes]
    if suffixes and suffixes[-1] == ".gz":
        suffixes = suffixes[:-1]
    fmt = FORMATS.get(suffixes[-1] if suffixes else "")
    if fmt is None:
        raise ValueError(f"unsupported file type: {path} (supported: {', '.join(FORMATS)})")
    return fmt


def _open_text(path: Path):
    return gzip.open(path, "rt", newline="") if path.suffix.lower() == ".gz" else open(path, newline="")


def _header(path: Path, sep: str) -> list[str]:
    with _open_text(path) as f:
        return next(csv.reader(f, delimiter=sep))


def _sniff_sep(path: Path) -> str:
    with _open_text(path) as f:
        sample = f.read(64 * 1024)
    try:
        return csv.Sniffer().sniff(sample, delimiters=",\t;|").delimiter
    except csv.Error:
        return ","


def _clean(arr: pa.ChunkedArray) -> pa.ChunkedArray:
    """Trim whitespace and turn NA spellings into nulls."""
    arr = pc.utf8_trim_whitespace(arr)
    return pc.if_else(pc.is_in(arr, value_set=pa.array(NA_VALUES)), pa.scalar(None, pa.string()), arr)


def _stringify(arr: pa.ChunkedArray) -> pa.ChunkedArray:
    if pa.types.is_timestamp(arr.type) or pa.types.is_date(arr.type):
        ts = arr.cast(pa.timestamp("s"))
        seconds = pc.cast(ts, pa.int64()).combine_chunks().to_numpy(zero_copy_only=False)
        all_midnight = bool(np.all(np.nan_to_num(seconds.astype(float)) % 86400 == 0))
        return pc.strftime(ts, format="%Y-%m-%d" if all_midnight else "%Y-%m-%d %H:%M:%S")
    if pa.types.is_dictionary(arr.type):
        arr = arr.cast(arr.type.value_type)
    return arr.cast(pa.string())


def _to_frame(table: pa.Table) -> pd.DataFrame:
    cols = {name: _clean(_stringify(table.column(i))) for i, name in enumerate(table.column_names)}
    out = pa.table(cols).to_pandas(types_mapper=lambda t: STRING if t == pa.string() else None)
    out.columns = [str(c) for c in out.columns]
    return out


def read_table(path: str | Path) -> pd.DataFrame:
    """Read a table with every cell as a stripped string (Arrow-backed), missing as NA."""
    path = Path(path)
    fmt = detect_format(path)
    if fmt in ("csv", "tsv", "txt"):
        sep = {"csv": ",", "tsv": "\t"}.get(fmt) or _sniff_sep(path)
        names = _header(path, sep)
        table = pacsv.read_csv(
            path,
            read_options=pacsv.ReadOptions(block_size=1 << 24),
            parse_options=pacsv.ParseOptions(delimiter=sep),
            convert_options=pacsv.ConvertOptions(
                column_types={n: pa.string() for n in names},
                null_values=NA_VALUES,
                strings_can_be_null=True,
                quoted_strings_can_be_null=True,
            ),
        )
    elif fmt == "xlsx":
        df = pd.read_excel(path, dtype=str, keep_default_na=False)
        table = pa.Table.from_pandas(df.astype(object), preserve_index=False)
    else:
        table = pq.read_table(path)
    return _to_frame(table)


def _format_column(col: pd.Series, spec: ColumnSpec | None) -> pa.Array:
    """Typed puppet column -> Arrow strings formatted the way the source wrote them."""
    params = spec.params if spec else {}
    if isinstance(col.dtype, pd.CategoricalDtype):
        cats = pa.array(col.cat.categories.astype(str).to_numpy(dtype=object), pa.string())
        codes = col.cat.codes.to_numpy()
        return pc.take(cats, pa.array(codes, mask=codes < 0))
    if pd.api.types.is_datetime64_any_dtype(col):
        ts = pa.array(col.to_numpy("datetime64[s]"), pa.timestamp("s"), mask=col.isna().to_numpy())
        return pc.strftime(ts, format=params.get("date_format") or "%Y-%m-%d")
    if pd.api.types.is_float_dtype(col):
        values = col.to_numpy(float)
        arr = pa.array(values, mask=np.isnan(values))
        decimals = params.get("decimals")
        if decimals is None:
            return arr.cast(pa.string())
        rounded = pc.round(arr, ndigits=decimals)
        # Through decimal128 so trailing zeros survive ("25.50", not "25.5").
        return pc.cast(rounded, pa.decimal128(38, decimals), safe=False).cast(pa.string())
    if pd.api.types.is_integer_dtype(col):
        return pa.array(col, from_pandas=True).cast(pa.string())
    return pa.array(col.astype(object).where(col.notna(), None).to_numpy(), pa.string(), from_pandas=True)


def to_text_frame(df: pd.DataFrame, specs: dict[str, ColumnSpec]) -> pd.DataFrame:
    table = pa.table({name: _format_column(df[name], specs.get(name)) for name in df.columns})
    return table.to_pandas(types_mapper=lambda t: STRING if t == pa.string() else None)


def write_table(df: pd.DataFrame, path: str | Path, specs: dict[str, ColumnSpec] | None = None) -> None:
    """Write a puppet. `specs` maps output column name -> spec, for formatting."""
    path = Path(path)
    fmt = detect_format(path)
    specs = specs or {}
    if fmt in ("csv", "tsv", "txt"):
        table = pa.table({name: _format_column(df[name], specs.get(name)) for name in df.columns})
        options = pacsv.WriteOptions(delimiter="," if fmt == "csv" else "\t", quoting_style="needed")
        sink = pa.CompressedOutputStream(str(path), "gzip") if path.suffix.lower() == ".gz" else str(path)
        pacsv.write_csv(table, sink, write_options=options)
        if not isinstance(sink, str):
            sink.close()
    elif fmt == "xlsx":
        if len(df) > XLSX_MAX_ROWS:
            raise ValueError(f"XLSX holds at most {XLSX_MAX_ROWS} rows; write CSV or Parquet instead")
        df.to_excel(path, index=False)
    else:
        pq.write_table(pa.Table.from_pandas(df, preserve_index=False), path)
