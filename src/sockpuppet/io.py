"""Reading and writing tables (CSV, TSV, XLSX, Parquet).

Everything is read as text so type inference sees the values exactly as
written (leading zeros in IDs, decimal places, date formats). Text formats go
through Arrow's multi-threaded CSV reader and writer; columns come back as
Arrow-backed pandas strings, which are compact and fast to process.
"""

from __future__ import annotations

import codecs
import csv
import gzip
import zlib
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

from .config import ColumnSpec
from .infer import ISO8601

NA_VALUES = ["", "NA", "N/A", "n/a", "NaN", "nan", "null", "NULL", "None", "#N/A", "?"]
STRING = pd.StringDtype("pyarrow")
XLSX_MAX_ROWS = 1_048_575

FORMATS = {
    ".csv": "csv",
    ".tsv": "tsv",
    ".tab": "tsv",
    ".maf": "tsv",
    ".txt": "txt",
    ".xlsx": "xlsx",
    ".parquet": "parquet",
    ".pq": "parquet",
    ".feather": "feather",
    ".arrow": "feather",
    ".ipc": "feather",
    ".jsonl": "jsonl",
    ".ndjson": "jsonl",
    ".xpt": "sas",  # read only: SAS transport (CDISC SDTM/ADaM deliveries) and SAS datasets
    ".sas7bdat": "sas",
}


class UnsupportedData(ValueError):
    pass


def detect_format(path: str | Path, reading: bool = False) -> str:
    """Format from the extension. When reading, an unknown extension (".data",
    ".dat", none) is read as delimited text if the file looks like text."""
    suffixes = [s.lower() for s in Path(path).suffixes]
    if suffixes and suffixes[-1] == ".gz":
        suffixes = suffixes[:-1]
    fmt = FORMATS.get(suffixes[-1] if suffixes else "")
    if fmt is None and reading and _looks_like_text(Path(path)):
        return "txt"
    if fmt is None:
        raise ValueError(f"unsupported file type: {path} (supported: {', '.join(FORMATS)})")
    return fmt


def _is_gzip(path: Path) -> bool:
    with open(path, "rb") as f:
        return f.read(2) == b"\x1f\x8b"  # by content: some gzipped files have no .gz suffix


def _open_bytes(path: Path):
    return gzip.open(path, "rb") if _is_gzip(path) else open(path, "rb")


UTF16_BOMS = (b"\xff\xfe", b"\xfe\xff")  # Excel's "Unicode Text" export is UTF-16 with a byte-order mark


def _looks_like_text(path: Path) -> bool:
    try:
        with _open_bytes(path) as f:
            head = f.read(64 * 1024)
        if head.startswith(UTF16_BOMS):
            head = head.decode("utf-16", errors="replace").encode("utf-8")
        return b"\0" not in head and not head.lstrip().startswith(b"<")  # XML/HTML isn't a table
    except OSError:
        return False


def _decodes(path: Path, encoding: str) -> bool:
    decoder = codecs.getincrementaldecoder(encoding)()
    try:
        with _open_bytes(path) as f:
            while chunk := f.read(1 << 24):
                decoder.decode(chunk)
        decoder.decode(b"", final=True)
        return True
    except UnicodeDecodeError:
        return False


@lru_cache(maxsize=64)
def _encoding_of(path: str, mtime: float, size: int) -> str:
    """UTF-8 when the whole file decodes as UTF-8; otherwise Windows-1252, then Latin-1
    (SAS and Excel exports from European studies often carry accents in these)."""
    with _open_bytes(Path(path)) as f:
        if f.read(2) in UTF16_BOMS:
            return "utf-16"
    return next(e for e in ("utf-8", "cp1252", "latin-1") if e == "latin-1" or _decodes(Path(path), e))


def text_encoding(path: Path) -> str:
    st = path.stat()
    return _encoding_of(str(path), st.st_mtime, st.st_size)


def _dedupe(names: list[str]) -> list[str]:
    """Make column names unique ("x", "x" -> "x", "x.2"); blank names become column_<i>."""
    out, seen = [], set()
    for i, name in enumerate(names):
        base = name or f"column_{i + 1}"
        candidate, k = base, 1
        while candidate in seen:
            k += 1
            candidate = f"{base}.{k}"
        seen.add(candidate)
        out.append(candidate)
    return out


def _is_number(field: str) -> bool:
    try:
        float(field)
        return True
    except ValueError:
        return False


def _open_text(path: Path):
    enc = text_encoding(path)
    enc = "utf-8-sig" if enc == "utf-8" else enc  # drop a byte-order mark from the header
    return gzip.open(path, "rt", newline="", encoding=enc) if _is_gzip(path) else open(path, newline="", encoding=enc)


def _header(path: Path, sep: str, skip: int = 0) -> list[str]:
    with _open_text(path) as f:
        for _ in range(skip):
            f.readline()
        return next(csv.reader(f, delimiter=sep))


def _sniff_sep(path: Path) -> str:
    with _open_text(path) as f:
        sample = f.read(64 * 1024)
    lines = sample.splitlines()
    if len(sample) == 64 * 1024 and len(lines) > 1:
        lines = lines[:-1]  # the last line may be cut off
    lines = [line for line in lines[:200] if line.strip()]
    best, best_score = ",", None
    for priority, sep in enumerate(",\t;|"):
        # The delimiter that splits every line into the same number (> 1) of fields wins;
        # csv.Sniffer is fooled by decimal commas in semicolon files ("70,5;1,80").
        counts = [len(row) for row in csv.reader(lines, delimiter=sep)]
        if not counts:
            continue
        mode = max(set(counts), key=counts.count)
        score = (mode > 1, counts.count(mode) / len(counts), -priority)
        if best_score is None or score > best_score:
            best, best_score = sep, score
    return best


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
    if path.name.lower().endswith((".vcf", ".vcf.gz", ".bcf")):
        raise UnsupportedData("VCF/BCF genotype files aren't supported: genotypes identify people directly and "
                              "need a dedicated model. Export the variant annotations as a table instead.")
    fmt = detect_format(path, reading=True)
    if fmt in ("csv", "tsv", "txt"):
        sep = "\t" if fmt == "tsv" else _sniff_sep(path)  # .csv too: European Excel writes ";"
        skip, header_line = _comment_lines(path, sep)
        names = [n.strip() for n in (header_line if header_line is not None else _header(path, sep, skip))]
        # A first row of only numbers (and missing markers) is data, not a header (UCI-style files).
        headerless = all(_is_number(n) or n in NA_VALUES for n in names) and any(_is_number(n) for n in names)
        names = [f"column_{i + 1}" for i in range(len(names))] if headerless else _dedupe(names)
        table = pacsv.read_csv(
            path,
            read_options=pacsv.ReadOptions(block_size=1 << 24, column_names=names, encoding=text_encoding(path),
                                           skip_rows=skip + (0 if headerless or header_line is not None else 1)),
            parse_options=pacsv.ParseOptions(delimiter=sep),
            convert_options=pacsv.ConvertOptions(
                column_types={n: pa.string() for n in names},
                null_values=NA_VALUES,
                strings_can_be_null=True,
                quoted_strings_can_be_null=True,
            ),
        )
    elif fmt == "xlsx":
        table = _pandas_table(pd.read_excel(path, na_values=NA_VALUES, keep_default_na=False))
    elif fmt == "sas":
        df = pd.read_sas(path, format="xport" if path.suffix.lower() == ".xpt" else "sas7bdat", encoding=None)
        table = _pandas_table(df)
    elif fmt == "feather":
        import pyarrow.feather as feather

        table = feather.read_table(path)
    elif fmt == "jsonl":
        import pyarrow.json as pajson

        table = pajson.read_json(path)
    else:
        table = pq.read_table(path)
    return _to_frame(table)


def _text_cell(v) -> str | None:
    if v is None or (not isinstance(v, (str, bytes)) and pd.isna(v)):
        return None
    if isinstance(v, bytes):  # SAS character values: UTF-8 if they decode, else Windows-1252
        try:
            v = v.decode("utf-8")
        except UnicodeDecodeError:
            v = v.decode("cp1252", errors="replace")
        return v.rstrip() or None
    if isinstance(v, float) and v.is_integer():
        return str(int(v))  # 63.0 in Excel or SAS is the integer 63
    return str(v)


def _pandas_table(df: pd.DataFrame) -> pa.Table:
    """A frame read by pandas (Excel, SAS) -> Arrow text columns; dates stay timestamps (stringified later)."""
    cols = {}
    for name in df.columns:
        c = df[name]
        if pd.api.types.is_datetime64_any_dtype(c):
            cols[str(name)] = pa.array(c.to_numpy("datetime64[s]"), mask=c.isna().to_numpy())
        else:
            cols[str(name)] = pa.array([_text_cell(v) for v in c], pa.string())
    return pa.table(cols)


def _comment_lines(path: Path, sep: str) -> tuple[int, list[str] | None]:
    """Leading comment lines to skip (MAF "#version 2.4", "## key=value" headers), and
    the header if it is itself written as a comment ("#CHROM\tPOS...")."""
    skip, last = 0, None
    with _open_text(path) as f:
        for line in f:
            if not line.startswith("#"):
                break
            skip += 1
            last = line
        else:
            line = ""
    if last is not None and not last.startswith("##") and line and \
            len(last.rstrip("\n").split(sep)) == len(line.rstrip("\n").split(sep)) > 1:
        # "#col1<TAB>col2..." with as many fields as the data: that line is the header.
        return skip, next(csv.reader([last[1:].rstrip("\n")], delimiter=sep))
    return skip, None


def _iso_text(ts: pa.Array, precision: dict, name: str) -> pa.Array:
    """ISO 8601 text with mixed precision: each value is cut to a precision drawn with the
    real column's frequencies ("2003", "2003-05", "2003-05-14", "2003-05-14T09:30")."""
    levels = np.array([int(k) for k in precision])
    probs = np.array(list(precision.values()), dtype=float)
    pick = np.random.default_rng(zlib.crc32(name.encode())).choice(levels, size=len(ts), p=probs / probs.sum())
    full = pc.strftime(ts, format="%Y-%m-%dT%H:%M:%S")
    out = full
    for n in np.unique(pick):  # one vectorized cut per precision
        out = pc.if_else(pa.array(pick == n), pc.utf8_slice_codeunits(full, 0, int(n)), out)
    return out


def _format_column(col: pd.Series, spec: ColumnSpec | None) -> pa.Array:
    """Typed puppet column -> Arrow strings formatted the way the source wrote them."""
    params = spec.params if spec else {}
    if isinstance(col.dtype, pd.CategoricalDtype):
        cats = pa.array(col.cat.categories.astype(str).to_numpy(dtype=object), pa.string())
        codes = col.cat.codes.to_numpy()
        return pc.take(cats, pa.array(codes, mask=codes < 0))
    if pd.api.types.is_datetime64_any_dtype(col):
        ts = pa.array(col.to_numpy("datetime64[s]"), pa.timestamp("s"), mask=col.isna().to_numpy())
        if params.get("date_format") == ISO8601:
            return _iso_text(ts, params.get("iso_precision") or {"10": 1.0}, spec.name if spec else "")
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
    if fmt not in ("csv", "tsv", "txt", "jsonl"):
        # Mixed-precision ISO dates ("2003", "2003-05-14") can't be one date type: written as text.
        iso = [name for name, spec in specs.items() if spec and spec.params.get("date_format") == ISO8601
               and name in df and pd.api.types.is_datetime64_any_dtype(df[name])]
        if iso:
            df = df.copy()
            for name in iso:
                df[name] = pd.Series(_format_column(df[name], specs[name]).to_pylist(), index=df.index, dtype=STRING)
    if fmt in ("csv", "tsv", "txt"):
        table = pa.table({name: _format_column(df[name], specs.get(name)) for name in df.columns})
        options = pacsv.WriteOptions(delimiter="," if fmt == "csv" else "\t", quoting_style="needed")
        sink = pa.CompressedOutputStream(str(path), "gzip") if path.suffix.lower() == ".gz" else str(path)
        pacsv.write_csv(table, sink, write_options=options)
        if not isinstance(sink, str):
            sink.close()
    elif fmt == "feather":
        import pyarrow.feather as feather

        feather.write_feather(pa.Table.from_pandas(df, preserve_index=False), str(path))
    elif fmt == "jsonl":
        text = to_text_frame(df, specs)
        text.astype(object).where(text.notna(), None).to_json(path, orient="records", lines=True, force_ascii=False)
    elif fmt == "xlsx":
        if len(df) > XLSX_MAX_ROWS:
            raise ValueError(f"XLSX holds at most {XLSX_MAX_ROWS} rows; write CSV or Parquet instead")
        out = df.copy()
        for name, col in out.items():  # date-only columns as dates, so Excel shows no 00:00:00
            spec = specs.get(name)
            if pd.api.types.is_datetime64_any_dtype(col) and "%H" not in ((spec.params.get("date_format") if spec else "") or ""):
                out[name] = col.dt.date
        out.to_excel(path, index=False)
    else:
        pq.write_table(pa.Table.from_pandas(df, preserve_index=False), path)
