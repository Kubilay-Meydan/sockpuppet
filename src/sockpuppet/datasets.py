"""One way in for any file: a table, or an omics matrix.

`load` reads a file into a Dataset of kind "table" (rows are records) or
"omics" (an OmicsData matrix: native formats such as h5ad or 10x, and tables
that turn out to be expression matrices). `make` builds the puppet and its
report; `save` writes it in the original or another format. `load_many`
handles several files at once (a multi-omics bundle): archives are unpacked,
per-sample quantification files (HTSeq, Salmon, kallisto, RSEM) are merged
into one matrix.
"""

from __future__ import annotations

import dataclasses
import re
import shutil
import tempfile
import zipfile
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd

from .config import ConfigError, PuppetConfig
from .engine import default_config, make_puppet
from .infer import NOT_ID_WORDS, STRING, has_id_hint, is_person_name
from .io import FORMATS as TABLE_FORMATS
from .io import UnsupportedData, read_table, write_table
from .omics import SHAPE_BELOW, default_omics_config, extract, make_omics_puppet, plan_matrix
from .omics_io import (EXTENSIONS, LABELS, OMICS_FORMATS, QUANT_FORMATS, OmicsData, _extract, _find_mtx, merge_samples,
                       read_omics, sniff, to_frame, write_omics)
from .omics_report import build_omics_report
from .report import build_report

TABLE_OUTPUTS = {"csv": ".csv", "tsv": ".tsv", "xlsx": ".xlsx", "parquet": ".parquet", "feather": ".feather",
                 "jsonl": ".jsonl"}
TABLE_LABELS = {"csv": "CSV", "tsv": "TSV", "xlsx": "Excel", "parquet": "Parquet", "feather": "Feather (Arrow)",
                "jsonl": "JSON lines"}


@dataclass
class Dataset:
    name: str
    kind: str                      # "table" | "omics"
    config: PuppetConfig
    df: pd.DataFrame | None = None  # tables
    data: OmicsData | None = None   # omics
    layout: dict = field(default_factory=dict)
    source_format: str = "csv"

    @property
    def rows(self) -> int:
        return len(self.df) if self.kind == "table" else self.data.shape[0]

    @property
    def cols(self) -> int:
        return self.df.shape[1] if self.kind == "table" else self.data.shape[1]


@dataclass
class Made:
    dataset: Dataset
    puppet: object                 # DataFrame (table) or OmicsData
    output_specs: dict
    report: dict
    mapping: dict
    warnings: list[str]
    info: dict


# --- loading ----------------------------------------------------------------------

def table_format(path: Path) -> str:
    suffixes = [s.lower() for s in path.suffixes if s.lower() != ".gz"]
    fmt = TABLE_FORMATS.get(suffixes[-1] if suffixes else "", "csv")
    return "tsv" if fmt == "txt" else fmt


def load(path: str | Path, name: str | None = None) -> Dataset:
    path = Path(path)
    name = name or path.name
    fmt = sniff(path)
    if fmt:
        data = read_omics(path, fmt)
        if data.shape[1] == 0:  # e.g. an RNA-seq series matrix: sample information only
            df = data.sample_info.astype(object).where(data.sample_info.notna(), None).astype(STRING)
            return _table(name, df, fmt)
        return Dataset(name, "omics", default_omics_config(data), data=data, source_format=fmt)
    df = read_table(path)
    if len(df) == 0 or df.shape[1] == 0:
        raise UnsupportedData("it has column names but no rows" if df.shape[1] else "it is empty")
    return _table(name, df, table_format(path))


def unreadable_reason(path: Path, error: Exception) -> str:
    """Why a file was left out, in plain words and without temporary paths."""
    if isinstance(error, UnsupportedData):
        return str(error)
    suffix = "".join(path.suffixes[-2:]).lower() or "no extension"
    if suffix.endswith((".xml", ".pdf", ".html", ".htm", ".doc", ".docx", ".json", ".png", ".jpg")):
        return f"it isn't a data table ({suffix})"
    text = str(error).replace(str(path), path.name).split("\n")[0]
    if "unsupported file type" in text:
        return f"I don't read {suffix} files"
    return f"I couldn't read it ({type(error).__name__}: {text[:160]})"


def _table(name: str, df: pd.DataFrame, source_format: str) -> Dataset:
    config, layout = default_config(df)
    if config.matrix:  # a table that is an expression matrix
        return Dataset(name, "omics", _omics_config_from_table(config, layout), data=from_frame(df, config, source_format),
                       layout=layout, source_format=source_format)
    if source_format not in TABLE_OUTPUTS and source_format != "series_matrix":
        source_format = "csv"
    return Dataset(name, "table", config, df=df, layout=layout, source_format=source_format)


def _omics_config_from_table(config: PuppetConfig, layout: dict) -> PuppetConfig:
    m = dict(config.matrix)
    sample_cols = []
    if m["features_axis"] == "columns":  # sample metadata columns, apart from the sample ID
        sample_cols = [c for c in config.columns if c.name in m["annotation_columns"] and c.type != "id"]
    m.update({"source": "table", "group_candidates": [c.name for c in sample_cols if c.type == "categorical"],
              "keep_annotations": True})
    return PuppetConfig(columns=sample_cols, fidelity=config.fidelity, seed=config.seed, matrix=m)


def from_frame(df: pd.DataFrame, config: PuppetConfig, source_format: str = "csv") -> OmicsData:
    """A table that is an expression matrix -> OmicsData (and back with to_table_frame)."""
    m = config.matrix
    mat = extract(df, config)
    annotations = m["annotation_columns"]
    if m["features_axis"] == "rows":
        feats = df[annotations].astype(object).where(df[annotations].notna(), None).reset_index(drop=True)
        if feats.shape[1] == 0:
            feats = pd.DataFrame({"id": [str(i) for i in range(len(df))]})
            id_name = None
        else:
            id_name = annotations[0]
            feats = feats.rename(columns={id_name: "id"})
        info = None
    else:
        id_col = next((c.name for c in config.columns if c.name in annotations and c.type == "id"), None)
        id_name = id_col
        feats = pd.DataFrame({"id": mat.genes})
        others = [c for c in annotations if c != id_col]
        info = df[others].astype(object).where(df[others].notna(), None).reset_index(drop=True) if others else None
    meta = {"origin": "table", "orientation": m["features_axis"], "id_name": id_name, "table_format": source_format}
    return OmicsData(mat.values, [str(s) for s in mat.sample_names], feats, info, "table", meta)


def to_table_frame(data: OmicsData) -> pd.DataFrame:
    """OmicsData -> the table layout it came from (genes x samples by default)."""
    orientation = data.meta.get("orientation", "rows")
    frame = to_frame(data, "rows" if orientation == "rows" else "columns")
    id_name = data.meta.get("id_name")
    if orientation == "rows":
        return frame.rename(columns={"id": id_name or "gene"})
    return frame.rename(columns={"sample": id_name or "sample"})


def load_many(paths: list[Path], names: list[str] | None = None,
              skipped: list[tuple[str, str]] | None = None) -> list[Dataset]:
    """Several files (a multi-omics bundle, or a set of related tables such as SDTM domains).
    Archives that aren't 10x matrices are unpacked; per-sample quantification files of one
    format become one matrix. A file that can't be read is left out and listed in `skipped`
    as (name, reason), so one empty domain or a define.xml doesn't stop the others."""
    unpacked: list[str] = []  # archives are unpacked to temp folders, removed once everything is in memory
    try:
        names = names or [p.name for p in paths]
        skipped = skipped if skipped is not None else []
        expanded: list[tuple[Path, str]] = []
        for path, name in zip(paths, names):
            lower = name.lower()
            if lower.endswith((".zip", ".tar.gz", ".tgz", ".tar")) and sniff(path) != "mtx":
                tmp = tempfile.mkdtemp(prefix="sockpuppet-bundle-")
                unpacked.append(tmp)
                root = _extract(path, Path(tmp))
                for f in sorted(p for p in root.rglob("*") if p.is_file() and not p.name.startswith(".")):
                    expanded.append((f, str(f.relative_to(root))))
            else:
                expanded.append((path, name))
        # A 10x Matrix Market set (matrix.mtx + features/genes.tsv + barcodes.tsv in one folder) is one dataset.
        folders = {path.parent for path, _ in expanded if path.name.lower().startswith("matrix.mtx")}
        mtx_folders = {f for f in folders if _find_mtx(f) == f}
        grouped = []
        for path, name in expanded:
            if path.parent in mtx_folders:
                if path.name.lower().startswith("matrix.mtx"):
                    grouped.append((path.parent, str(Path(name).parent) or path.parent.name))
                continue
            grouped.append((path, name))
        expanded = grouped
        quant: dict[str, list[OmicsData]] = {}
        out: list[Dataset] = []
        for path, name in expanded:
            try:
                fmt = sniff(path)
                if fmt in QUANT_FORMATS:
                    quant.setdefault(fmt, []).append(read_omics(path, fmt))
                else:
                    out.append(load(path, name))
            except Exception as e:  # noqa: BLE001 - reported per file
                skipped.append((name, unreadable_reason(path, e)))
        for fmt, parts in quant.items():
            data = merge_samples(parts)
            out.append(Dataset(f"{LABELS[fmt]} ({len(parts)} samples)", "omics", default_omics_config(data), data=data,
                               source_format=fmt))
        return out
    finally:
        for tmp in unpacked:
            shutil.rmtree(tmp, ignore_errors=True)


# --- conversions ------------------------------------------------------------------

def as_table(ds: Dataset) -> Dataset:
    if ds.kind == "table":
        return ds
    df = to_table_frame(ds.data) if ds.data.fmt == "table" else to_frame(ds.data, "rows")
    df = df.astype(object).where(df.notna(), None).astype(STRING)
    config, layout = default_config(df)
    config.matrix = None
    fmt = ds.data.meta.get("table_format", "csv") if ds.data.fmt == "table" else "tsv"
    return Dataset(ds.name, "table", config, df=df, layout={"kind": "table"}, source_format=fmt)


def as_omics(ds: Dataset, features_axis: str = "rows") -> Dataset:
    if ds.kind == "omics":
        return ds
    config, _ = default_config(ds.df)
    layout = {"kind": "matrix", "features_axis": features_axis, "reason": "set by you"}
    matrix = plan_matrix(ds.df, config.columns, layout)
    if not matrix:
        raise ValueError("this table has fewer than three numeric columns to treat as samples")
    config.matrix = matrix
    data = from_frame(ds.df, config, ds.source_format)
    if len(data.samples) < SHAPE_BELOW:  # as when an omics file is opened: few samples start at Shape
        config.fidelity = "shape"
    return Dataset(ds.name, "omics", _omics_config_from_table(config, layout),
                   data=data, layout=layout, source_format=ds.source_format)


# --- making and saving ----------------------------------------------------------------

def make(ds: Dataset, config: PuppetConfig, secret_key: bytes, **dp) -> Made:
    """`dp`: dp_pool, dp_tables and dp_person for a table in a differentially private set
    (see make_bundle)."""
    if ds.kind == "table":
        result = make_puppet(ds.df, config, secret_key, **dp)
        report = build_report(ds.df, result.puppet, config, secret_key)
        return Made(ds, result.puppet, result.output_specs, report, result.mapping, result.warnings, result.info)
    result = make_omics_puppet(ds.data, config, secret_key)
    report = build_omics_report(ds.data, result.puppet, result.groups, result.slots, config)
    return Made(ds, result.puppet, {}, report, result.mapping, result.warnings, result.info)


def output_formats(ds: Dataset) -> list[tuple[str, str]]:
    """Formats this dataset can be saved as, the source format first."""
    if ds.kind == "table":
        options = list(TABLE_OUTPUTS) + (["series_matrix"] if ds.source_format == "series_matrix" else [])
    else:
        options = ["csv", "tsv", "parquet", "gct", "h5ad"]
        if ds.data.is_counts():
            options += ["mtx", "10x_h5", "featurecounts", "loom"]
        else:
            options += ["loom"]
        if ds.data.sample_info is not None:
            options.append("series_matrix")
        if ds.source_format in QUANT_FORMATS:
            options.append(ds.source_format)
    first = ds.source_format if ds.source_format in options else ("tsv" if ds.kind == "omics" else "csv")
    ordered = [first] + [o for o in options if o != first]
    return [(o, LABELS.get(o) or TABLE_LABELS.get(o, o)) for o in ordered]


def suffix_for(fmt: str) -> str:
    return TABLE_OUTPUTS.get(fmt) or EXTENSIONS[fmt]


def save(made: Made, path: str | Path, fmt: str | None = None) -> Path:
    path = Path(path)
    ds = made.dataset
    fmt = fmt or output_formats(ds)[0][0]
    if ds.kind == "table":
        if fmt == "series_matrix":  # sample information only, back in GEO's layout
            from .io import to_text_frame
            import numpy as np

            info = to_text_frame(made.puppet, made.output_specs).astype(object)
            samples = info["geo_accession"].astype(str).tolist() if "geo_accession" in info else \
                [f"sample{i + 1}" for i in range(len(info))]
            data = OmicsData(np.zeros((len(info), 0)), samples, pd.DataFrame({"id": []}), info, "series_matrix", {})
            return write_omics(data, path, "series_matrix")
        write_table(made.puppet, path, made.output_specs)
        return path
    puppet: OmicsData = made.puppet
    if fmt in TABLE_OUTPUTS:
        frame = to_table_frame(puppet) if puppet.fmt == "table" else to_frame(puppet, "rows")
        write_table(frame, path)
        return path
    if fmt == "featurecounts" and "Chr" not in puppet.features:  # featureCounts needs its annotation columns
        feats = puppet.features[["id"]].copy()
        for col, value in (("Chr", "NA"), ("Start", "0"), ("End", "0"), ("Strand", "+"), ("Length", "0")):
            feats[col] = value
        puppet = replace(puppet, features=feats)
    return write_omics(replace(puppet, fmt=fmt), path, fmt)


def default_output_name(ds: Dataset, fmt: str) -> str:
    stem = Path(ds.name).name
    suffixes = sorted(set(TABLE_OUTPUTS.values()) | set(EXTENSIONS.values()) | {".gz", ".txt", ".h5", ".zip", ".tar"},
                      key=len, reverse=True)
    changed = True
    while changed:  # strip stacked suffixes: _series_matrix.txt.gz, .tar.gz, ...
        changed = False
        for suffix in suffixes:
            if stem.lower().endswith(suffix.lower()) and len(stem) > len(suffix):
                stem, changed = stem[: -len(suffix)], True
    stem = stem.split(".")[0] or "data"
    return f"{stem}.puppet{suffix_for(fmt)}"


# --- bundles (multi-omics) ------------------------------------------------------------

def _link_keys(value: str) -> list[str]:
    """Ways a metadata cell can name a sample: the value, or what follows "Sample name: "."""
    keys = [value.strip()]
    if ": " in value:
        keys.append(value.split(": ", 1)[1].strip())
    return [k for k in keys if k]


def _matches(sample: str, key: str) -> bool:
    """Exact, or the sample name starts with the key at a separator (MCL1-LA_BC2CT... ~ MCL1-LA)."""
    return sample == key or (sample.startswith(key) and not sample[len(key)].isalnum())


def match_samples(samples: list[str], values: list[str]) -> dict[str, tuple[int, str]]:
    """Sample name -> (row index, matching key), where each sample matches exactly one row
    and vice versa."""
    candidates: dict[str, dict[int, str]] = {}
    for row, value in enumerate(values):
        if value is None:
            continue
        for key in _link_keys(str(value)):
            for sample in samples:
                if _matches(sample, key):
                    candidates.setdefault(sample, {})[row] = key
    unique = {s: next(iter(rows.items())) for s, rows in candidates.items() if len(rows) == 1}
    counts: dict[int, int] = {}
    for row, _ in unique.values():
        counts[row] = counts.get(row, 0) + 1
    return {s: rk for s, rk in unique.items() if counts[rk[0]] == 1}


def _key_text(s: pd.Series) -> pd.Series:
    """IDs as text, with whole numbers written one way: "1001.0" (pandas writes integer
    columns with gaps as floats) and "1001" are the same subject."""
    text = s.astype(STRING)
    return text.str.replace(r"^(-?\d+)\.0+$", r"\1", regex=True).astype(object).where(text.notna(), None)


SMALL_NUMBER = re.compile(r"-?\d{1,4}")


def shared_ids(datasets: list[Dataset], min_overlap: float = 0.5) -> list[dict]:
    """ID columns that join tables (SDTM's USUBJID across DM, AE, LB, ...). Two kinds of
    evidence: the same column name in two or more tables, typed `id` in at least half of
    them, with overlapping values; or ID columns with different names whose values overlap
    (patients.Id = encounters.PATIENT = claims.PATIENTID). Each key lists the column it has
    in every table (`columns`) and whether it names people (`person`). Pseudonyms come
    from one key for every file, so a real ID gets the same fake ID in each puppet as long
    as every table pseudonymizes that column; make_bundle makes sure."""
    tables = [i for i, ds in enumerate(datasets) if ds.kind == "table"]
    cache: dict[tuple[int, str], set] = {}

    def values(i: int, name: str) -> set:
        if (i, name) not in cache:
            cache[(i, name)] = set(_key_text(datasets[i].df[name]).dropna().unique())
        return cache[(i, name)]

    def overlaps(a: set, b: set, at_least: int = 1) -> bool:
        common = len(a & b) if a and b else 0
        return common >= at_least and common >= min_overlap * min(len(a), len(b))

    def distinctive(a: set, b: set) -> bool:
        """Shared values that are more than small numbers: codes 1-20 turn up in any counter."""
        return sum(not SMALL_NUMBER.fullmatch(v) for v in a & b) >= 3

    def by_chance(a: set, b: set) -> bool:
        """Numbers that overlap only because one column fills the other's range: a row
        counter (labevent_id) holds most numbers from 50800 to 53000, so it contains item
        codes (itemid) without being the same key."""
        small, large = sorted((a, b), key=len)
        if not small or not all(x.isdigit() for x in small) or not all(x.isdigit() for x in large):
            return False
        nums = [int(x) for x in small]
        lo, hi = min(nums), max(nums)
        inside = sum(lo <= int(x) <= hi for x in large)
        return inside >= 0.5 * (hi - lo + 1)

    parent: dict[tuple[int, str], tuple[int, str]] = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        parent[find(a)] = find(b)

    # 1. the same name in several tables
    by_name: dict[str, list[int]] = {}
    for i in tables:
        for spec in datasets[i].config.columns:
            by_name.setdefault(spec.name, []).append(i)
    for name, where in by_name.items():
        if len(where) < 2 or not any(datasets[i].config.column(name).type == "id" for i in where):
            continue
        joined = sorted({i for a in where for b in where if a < b and overlaps(values(a, name), values(b, name))
                         for i in (a, b)})
        ids = sum(datasets[i].config.column(name).type == "id" for i in joined)
        # Mostly IDs (half will do for an ID-like name such as USUBJID or customer_id): VISIT,
        # unique only in the visit list, is not a key.
        id_name = has_id_hint(name) or (str(name).lower().endswith("id") and len(str(name)) > 3
                                        and str(name).lower() not in NOT_ID_WORDS)
        if len(joined) >= 2 and (ids * 2 > len(joined) or (ids * 2 == len(joined) and id_name)):
            for i in joined:
                union((i, name), (joined[0], name))
    # 2. different names, same values: only ID columns, and at least 3 shared values, so
    # small codes (1, 2, 3) or one study name don't link unrelated tables
    cand = [(i, spec.name) for i in tables for spec in datasets[i].config.columns
            if spec.type == "id" or (has_id_hint(spec.name) and spec.type != "empty")]
    for x in range(len(cand)):
        for y in range(x + 1, len(cand)):
            (i, a), (j, b) = cand[x], cand[y]
            if i == j or a == b:
                continue
            typed = [datasets[i].config.column(a).type, datasets[j].config.column(b).type]
            if ("id" in typed and overlaps(values(i, a), values(j, b), at_least=3)
                    and distinctive(values(i, a), values(j, b)) and not by_chance(values(i, a), values(j, b))):
                union((i, a), (j, b))
    groups: dict = {}
    for node in list(parent):
        groups.setdefault(find(node), []).append(node)
    keys = []
    for nodes in groups.values():
        columns: dict[int, str] = {}
        seen = pd.Series([name for _, name in nodes]).value_counts()
        # one column per table: the name the tables share, then a person-like ID, then an ID
        for i, name in sorted(nodes, key=lambda n: (n[0], -seen[n[1]], not is_person_name(n[1]),
                                                    datasets[n[0]].config.column(n[1]).type != "id")):
            columns.setdefault(i, name)
        if len(columns) < 2:
            continue
        names = list(columns.values())
        column = max(dict.fromkeys(names), key=names.count)
        keys.append({"column": column, "tables": sorted(columns), "columns": columns,
                     "values": len(set.union(*(values(i, c) for i, c in columns.items()))),
                     "person": sum(is_person_name(c) for c in names)})
    first_seen = {name: k for k, name in enumerate(by_name)}
    keys.sort(key=lambda k: (-k["person"], first_seen.get(k["column"], 0)))
    for k in keys:
        k["person"] = k["person"] > 0
    return keys


def person_key(keys: list[dict]) -> dict | None:
    """The key that identifies people, if the names say so (USUBJID, subject_id, PATIENT)."""
    return next((k for k in keys if k.get("person")), None)


def detect_links(datasets: list[Dataset]) -> list[dict]:
    """For each omics dataset, the table column that names its samples (exactly, or as a
    prefix such as GEO's "Sample name: MCL1-LA" for MCL1-LA_BC2CTUACXX_...)."""
    links = []
    for i, ds in enumerate(datasets):
        if ds.kind != "omics":
            continue
        best = None
        for j, other in enumerate(datasets):
            if other.kind != "table":
                continue
            for col in other.df.columns:
                values = other.df[col].astype(object).where(other.df[col].notna(), None).tolist()
                matched = match_samples(ds.data.samples, values)
                if matched and (best is None or len(matched) > best["matched"]):
                    best = {"omics": i, "table": j, "column": col, "matched": len(matched),
                            "samples": len(ds.data.samples), "rows": {s: int(r) for s, (r, _) in matched.items()},
                            "keys": {s: k for s, (_, k) in matched.items()}}
        if best and best["matched"] >= max(1, 0.5 * best["samples"]):
            links.append(best)
    return links


def group_candidates(datasets: list[Dataset], link: dict) -> list[str]:
    table = datasets[link["table"]]
    return [c.name for c in table.config.columns if c.type == "categorical" and c.name != link["column"]]


def apply_groups(datasets: list[Dataset], link: dict, column: str | None) -> None:
    """Use a metadata column as the sample groups of the linked omics dataset."""
    omics = datasets[link["omics"]]
    if not column:
        omics.config.matrix["groups"] = {}
        return
    table = datasets[link["table"]].df
    labels = table[column].astype(object).fillna("NA").astype(str).tolist()
    omics.config.matrix["groups"] = {s: labels[link["rows"][s]] if s in link["rows"] else "NA" for s in omics.data.samples}
    omics.config.matrix["group_column"] = None


def echo_columns(datasets: list[Dataset], link: dict, group_column: str | None = None) -> list[str]:
    """The link column plus any other column that repeats the sample key on most matched rows
    (GEO metadata often has title "MCL1-LA" and description "Sample name: MCL1-LA"). All of
    them get the same key replacement, so every one of them still joins on the puppets."""
    table = datasets[link["table"]].df
    out = [link["column"]]
    rows = [(row, link["keys"][s]) for s, row in link["rows"].items()]
    for c in table.columns:
        if c in out or c == group_column or not rows:
            continue
        col = table[c]
        hits = sum(1 for row, key in rows if pd.notna(col.iat[row]) and key in str(col.iat[row]))
        if hits >= 0.8 * len(rows):
            out.append(c)
    return out


def align_linked_table(datasets: list[Dataset], link: dict, group_column: str | None) -> None:
    """Keep the linked table's rows in sample order, with its group column alongside, so the
    puppets join and the groups agree across files. Columns holding the sample key are
    rewritten by `make_bundle` (pseudonymized consistently with the matrix's sample names)."""
    table = datasets[link["table"]]
    for name in echo_columns(datasets, link, group_column):
        spec = table.config.column(name)
        if spec.action != "drop":
            spec.type, spec.action = "id", "pseudonymize"  # what ends up in the file (rewritten below), so the report says so
    if group_column:
        table.config.column(group_column).action = "keep"
    table.config.shuffle_real_columns = False


def linked_names(datasets: list[Dataset], link: dict, secret_key: bytes,
                 column_name: str | None = None) -> tuple[dict[str, str], list]:
    """Puppet sample names and the matching puppet values of a column holding the sample key.

    Exact matches: both become pseudonym(name). Prefix matches (MCL1-LA_BC2CT... named
    "Sample name: MCL1-LA" in the metadata) become pseudonym(key) + pseudonym(rest) and
    "Sample name: " + pseudonym(key), so the same join works on the puppets."""
    from .pseudonym import Pseudonymizer

    pseudo = Pseudonymizer(secret_key)
    table = datasets[link["table"]].df
    name = column_name or link["column"]
    column = table[name].astype(object).where(table[name].notna(), None).tolist()
    names: dict[str, str] = {}
    values = [None if v is None else pseudo.fake(str(v)) for v in column]  # unmatched rows: plain pseudonyms
    for sample, row in link["rows"].items():
        key = link["keys"][sample]
        fake_key = pseudo.fake(key)
        rest = sample[len(key):]
        names[sample] = fake_key + (pseudo.fake(rest) if rest else "")
        if column[row] is not None:
            values[row] = str(column[row]).replace(key, fake_key)
    return names, values


def make_bundle(datasets: list[Dataset], links: list[dict], group_column: str | None, secret_key: bytes,
                keys: list[dict] | None = None) -> list[Made]:
    """Puppets for every dataset, with linked samples consistent across files."""
    datasets = list(datasets)
    keys = shared_ids(datasets) if keys is None else keys
    if any(ds.kind == "table" and ds.config.dp for ds in datasets):
        return _make_dp_bundle(datasets, keys, secret_key)
    for key in keys:
        for i, name in key_columns(key).items():  # the same IDs pseudonymized the same way everywhere, so joins hold
            spec = datasets[i].config.column(name)
            if spec.action != "drop":
                spec.type, spec.action = "id", "pseudonymize"
                spec.params.pop("namespace", None)
                col = datasets[i].df[name]
                same = _key_text(col)
                if not same.equals(col.astype(object).where(col.notna(), None)):  # "1001.0" -> "1001" before pseudonyms
                    datasets[i] = dataclasses.replace(datasets[i], df=datasets[i].df.assign(**{name: same.astype(STRING)}))
    overrides: dict[int, list] = {}
    for link in links:
        group = group_column if group_column in datasets[link["table"]].df.columns else None
        if group:
            apply_groups(datasets, link, group)
        align_linked_table(datasets, link, group)
        names, _ = linked_names(datasets, link, secret_key)
        datasets[link["omics"]].config.matrix["sample_names"] = names
        for column in echo_columns(datasets, link, group):
            if datasets[link["table"]].config.column(column).action != "drop":
                overrides.setdefault(link["table"], []).append((column, linked_names(datasets, link, secret_key, column)[1]))
    made = [make(ds, ds.config, secret_key) for ds in datasets]
    for t, cols in overrides.items():
        puppet = made[t].puppet
        for column, values in cols:
            out = made[t].dataset.config.column(column).output_name
            n = len(puppet)
            puppet[out] = pd.Series((values * (n // max(len(values), 1) + 1))[:n], dtype=object)
        made[t].warnings = [w for w in made[t].warnings if "kept verbatim" not in w or
                            not any(c in w for c, _ in cols)]
    return made


def key_columns(key: dict) -> dict[int, str]:
    """{table: its column} for a shared key (the same name everywhere in older keys)."""
    cols = key.get("columns") or {i: key["column"] for i in key["tables"]}
    return {int(i): c for i, c in cols.items()}


def _bridge(datasets: list[Dataset], keys: list[dict], person: dict[int, str], i: int):
    """Who each row of table `i` belongs to, through another key: table i has an admission
    ID, a table that has both the admission ID and the person column maps one to the
    other. Returns (person per row, label, share of rows linked), or None."""
    best = None
    for key in keys:
        cols = key_columns(key)
        if i not in cols:
            continue
        for h in cols:
            if h == i or h not in person:
                continue
            pair = pd.DataFrame({"k": _key_text(datasets[h].df[cols[h]]), "p": _key_text(datasets[h].df[person[h]])}).dropna()
            if pair.empty or (pair.groupby("k")["p"].nunique() > 1).any():
                continue  # not one person per value: no bridge
            mapping = pair.drop_duplicates("k").set_index("k")["p"]
            who = _key_text(datasets[i].df[cols[i]]).map(mapping)
            share = float(who.notna().mean()) if len(who) else 0.0
            if share > 0 and (best is None or share > best[2]):
                best = (who, f"{person[h]} (through {cols[i]})", share)
    return best


def _make_dp_bundle(datasets: list[Dataset], keys: list[dict], secret_key: bytes) -> list[Made]:
    """A differentially private set of tables. Each person is protected across the whole
    set: the budget is split over the tables that hold the person key, plus one share for a
    pool of fresh person IDs that every table draws from, so the puppets still join on it.

    The person key is found automatically: the shared key whose names say it identifies
    people (USUBJID; patients.Id = encounters.PATIENT = claims.PATIENTID, linked by value).
    A table without it but with another key (an admission ID) is linked to people through a
    table that has both, and shares the budget too. Only tables with no link to people
    (trial design, code lists) are protected row by row, with the full budget."""
    from .dp import noise_rng, split, unit_pool

    first = next(ds for ds in datasets if ds.kind == "table" and ds.config.dp)
    if any(ds.kind != "table" for ds in datasets):
        raise ConfigError("differential privacy is for tables; this set has omics matrices")
    # The person column chosen in any table (the UI sets it per file); else "auto" if any
    # table asks for that; else none.
    units = [ds.config.dp.get("unit", "auto") if ds.config.dp else "auto" for ds in datasets]
    chosen = next((u for u in units if u and u != "auto"), "auto" if "auto" in units else None)
    if chosen and chosen != "auto":  # a column name: its key across tables, or that name wherever it is
        key = next((k for k in keys if chosen in key_columns(k).values()), None)
        person = key_columns(key) if key else {i: chosen for i, ds in enumerate(datasets) if chosen in ds.df.columns}
        if not person:
            raise ConfigError(f"differential privacy: no table has the unit column {chosen!r}")
    elif chosen == "auto":
        key = person_key(keys)
        person = key_columns(key) if key else {}
        if not person:  # one table naming people, the rest unlinked
            from .dp import detect_unit

            person = {i: u for i, ds in enumerate(datasets) if (u := detect_unit(ds.df, ds.config))}
    else:
        person = {}
    bridged = {i: b for i in range(len(datasets)) if i not in person and (b := _bridge(datasets, keys, person, i))}
    holders = sorted(set(person) | set(bridged))
    pool = None
    if person:
        rho, delta = split(first.config, len(holders) + 1)
        pool = unit_pool([datasets[i].df[c] for i, c in person.items()], rho, delta,
                         noise_rng(secret_key, first.config.seed, "pool"))
    made = []
    for i, ds in enumerate(datasets):
        dp = {k: v for k, v in first.config.dp.items() if k not in ("unit", "unit_label")}
        extra: dict = {"dp_tables": len(holders) + 1 if i in holders else 1}
        if i in person:
            dp["unit"] = person[i]
            extra["dp_pool"] = pool
        elif i in bridged:
            who, label, share = bridged[i]
            dp.update(unit=None, unit_label=label)
            extra["dp_person"] = who
        else:
            dp["unit"] = None
        ds.config.dp = dp
        m = make(ds, ds.config, secret_key, **extra)
        if i in bridged and bridged[i][2] < 1:
            m.warnings.append(f"{1 - bridged[i][2]:.0%} of rows couldn't be linked to a person through "
                              f"{bridged[i][1].split('(through ')[1][:-1]}; each of those rows counts as its own person")
        if not holders and i == 0:
            m.warnings.append("no column naming people was found, so each row is protected on its own; if people "
                              "have several rows, choose the person column")
        made.append(m)
    return made


def save_bundle(made: list[Made], path: str | Path, formats: dict[int, str] | None = None) -> Path:
    """All puppets in one zip, with a short README; reports stay local."""
    path = Path(path)
    formats = formats or {}
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        lines = ["Sock Puppet bundle: synthetic stand-ins for the files below. No real values.", ""]
        for i, m in enumerate(made):
            fmt = formats.get(i) or output_formats(m.dataset)[0][0]
            name = default_output_name(m.dataset, fmt)
            out = save(m, Path(tmp) / name, fmt)
            z.write(out, name)
            lines.append(f"- {name}  (from {m.dataset.name}; privacy: {m.report['privacy']['label']})")
            d = m.info.get("dp")
            if d:
                who = f"each person ({d['unit_label']})" if d.get("unit_label") else "each row"
                lines.append(f"  Differential privacy: epsilon = {d['epsilon']:g}, delta = {d['delta']:g} for {who}"
                             + (", shared across the files that hold that person" if d["tables"] > 1 else "") + ".")
        z.writestr("README.txt", "\n".join(lines) + "\n")
    return path
