"""Reading and writing omics formats.

Every format is read into an `OmicsData`: a samples x features matrix (dense, or
scipy sparse for single-cell data), sample names, a feature table (the feature
ID plus annotations such as gene symbol or length), an optional sample table
(GEO characteristics, AnnData obs, Loom column attributes) and the notes a
writer needs to produce the same format again.

| format          | read                                   | write                      |
|-----------------|----------------------------------------|----------------------------|
| gct             | .gct 1.2 and 1.3                       | 1.2, or 1.3 with sample table |
| series_matrix   | GEO *_series_matrix.txt(.gz)           | same layout                |
| featurecounts   | featureCounts output (# Program line)  | same layout                |
| mtx             | 10x Matrix Market folder / .zip / .tar.gz / matrix.mtx(.gz) | .zip (v2 or v3 names) |
| 10x_h5          | Cell Ranger HDF5, v2 and v3            | v3                         |
| h5ad            | AnnData (encoding 0.1.0; dense, CSR, CSC) | AnnData 0.1.0           |
| loom            | Loom 2/3                               | Loom 3                     |
| htseq, salmon, kallisto, rsem | one file per sample; several merge into one matrix | .zip, one file per sample |

HDF5 formats need h5py (`pip install sockpuppet[omics]`).
"""

from __future__ import annotations

import gzip
import io
import re
import tarfile
import tempfile
import zipfile
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io
import scipy.sparse as sp

OMICS_FORMATS = ("gct", "series_matrix", "featurecounts", "mtx", "10x_h5", "h5ad", "loom",
                 "htseq", "salmon", "kallisto", "rsem")
QUANT_FORMATS = ("htseq", "salmon", "kallisto", "rsem")
EXTENSIONS = {"gct": ".gct", "series_matrix": "_series_matrix.txt", "featurecounts": ".featureCounts.txt",
              "mtx": ".mtx.zip", "10x_h5": ".h5", "h5ad": ".h5ad", "loom": ".loom",
              "htseq": ".htseq.zip", "salmon": ".salmon.zip", "kallisto": ".kallisto.zip", "rsem": ".rsem.zip"}
LABELS = {"gct": "GCT", "series_matrix": "GEO series matrix", "featurecounts": "featureCounts", "mtx": "10x Matrix Market",
          "10x_h5": "10x HDF5", "h5ad": "AnnData", "loom": "Loom", "htseq": "HTSeq-count", "salmon": "Salmon quant.sf",
          "kallisto": "kallisto abundance", "rsem": "RSEM results"}

# Value column and annotation columns of per-sample quantification files.
QUANT_COLUMNS = {
    "salmon": ("Name", "NumReads", ["Length", "EffectiveLength"]),
    "kallisto": ("target_id", "est_counts", ["length", "eff_length"]),
    "rsem": ("gene_id", "expected_count", ["transcript_id(s)", "length", "effective_length"]),
}


class OmicsFormatError(ValueError):
    pass


@dataclass
class OmicsData:
    values: np.ndarray | sp.csr_matrix   # samples x features
    samples: list[str]
    features: pd.DataFrame               # one row per feature; first column is the feature ID
    sample_info: pd.DataFrame | None = None  # one row per sample (text), same order as `samples`
    fmt: str = "tsv"
    meta: dict = field(default_factory=dict)

    @property
    def shape(self) -> tuple[int, int]:
        return self.values.shape

    @property
    def sparse(self) -> bool:
        return sp.issparse(self.values)

    def dense(self) -> np.ndarray:
        return self.values.toarray() if self.sparse else np.asarray(self.values)

    def is_counts(self) -> bool:
        v = self.values.data if self.sparse else np.asarray(self.values)
        v = v[np.isfinite(v)]
        if v.size == 0:
            return True
        sample = v if v.size < 2_000_000 else np.random.default_rng(0).choice(v, 2_000_000)
        return bool(np.all(sample >= 0) and np.mean(np.mod(sample, 1) == 0) > 0.99)

    def is_fraction(self) -> bool:
        v = self.values.data if self.sparse else np.asarray(self.values)
        v = v[np.isfinite(v)]
        return v.size > 0 and bool(v.min() >= 0 and v.max() <= 1) and not self.is_counts()


# --- helpers -------------------------------------------------------------------

def _open_text(path: Path):
    from .io import text_encoding  # UTF-8, or Windows-1252/Latin-1 for files that aren't UTF-8

    enc = text_encoding(path)
    enc = "utf-8-sig" if enc == "utf-8" else enc
    return io.TextIOWrapper(gzip.open(path), encoding=enc) if _is_gz(path) else open(path, encoding=enc)


def _is_gz(path: Path) -> bool:
    with open(path, "rb") as f:
        return f.read(2) == b"\x1f\x8b"


def _head(path: Path, n: int = 5) -> list[str]:
    try:
        with _open_text(path) as f:
            return [f.readline() for _ in range(n)]
    except (UnicodeDecodeError, OSError):
        return []


def _features_frame(ids, **columns) -> pd.DataFrame:
    df = pd.DataFrame({"id": [str(x) for x in ids]})
    for name, values in columns.items():
        df[name] = [None if v is None else str(v) for v in values]
    return df


def _numeric(block: pd.DataFrame) -> np.ndarray:
    return block.apply(pd.to_numeric, errors="coerce").to_numpy(float)


# --- detection -----------------------------------------------------------------

def sniff(path: str | Path) -> str | None:
    """The omics format of a file or folder, or None for an ordinary table."""
    path = Path(path)
    name = path.name.lower()
    if path.is_dir():
        return "mtx" if _find_mtx(path) else None
    if name.endswith((".h5ad",)):
        return "h5ad"
    if name.endswith(".loom"):
        return "loom"
    if name.endswith((".h5", ".hdf5")):
        return "10x_h5"
    if name.endswith((".mtx", ".mtx.gz")):
        return "mtx"
    if name.endswith((".zip", ".tar.gz", ".tgz", ".tar")):
        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = _extract(path, Path(tmp))
                return "mtx" if _find_mtx(root) else None
        except (zipfile.BadZipFile, tarfile.TarError, OSError):
            return None
    head = _head(path)
    if not head or not head[0]:
        return None
    first = head[0].rstrip("\n")
    if first.startswith("#1.2") or first.startswith("#1.3"):
        return "gct"
    if first.startswith("!Series_") or "_series_matrix" in name:
        return "series_matrix"
    if first.startswith("# Program:featureCounts"):
        return "featurecounts"
    cells = first.split("\t")
    if cells[:5] == ["Name", "Length", "EffectiveLength", "TPM", "NumReads"]:
        return "salmon"
    if cells[:5] == ["target_id", "length", "eff_length", "est_counts", "tpm"]:
        return "kallisto"
    if cells[:1] == ["gene_id"] and "expected_count" in cells and "effective_length" in cells:
        return "rsem"
    if len(cells) == 2 and re.fullmatch(r"\d+", cells[1].strip() or "x") and not re.fullmatch(r"[\d.]+", cells[0]):
        rows = [h.rstrip("\n").split("\t") for h in head if h.strip()]
        if all(len(r) == 2 and r[1].strip().isdigit() for r in rows):
            return "htseq"
    return None


# --- readers ----------------------------------------------------------------------

def read_omics(path: str | Path, fmt: str | None = None) -> OmicsData:
    path = Path(path)
    fmt = fmt or sniff(path)
    readers = {"gct": read_gct, "series_matrix": read_series_matrix, "featurecounts": read_featurecounts,
               "mtx": read_mtx, "10x_h5": read_10x_h5, "h5ad": read_h5ad, "loom": read_loom,
               "htseq": read_htseq, "salmon": read_quant, "kallisto": read_quant, "rsem": read_quant}
    if fmt not in readers:
        raise OmicsFormatError(f"{path.name} is not a recognized omics format")
    data = readers[fmt](path)
    data.fmt = fmt
    return data


def read_gct(path: Path) -> OmicsData:
    with _open_text(path) as f:
        version = f.readline().strip()
        dims = f.readline().rstrip("\n").split("\t")
        if version.startswith("#1.3"):
            n_rows, n_cols, n_rowmeta, n_colmeta = (int(x) for x in dims[:4])
            header = f.readline().rstrip("\n").split("\t")
            samples = header[1 + n_rowmeta:]
            colmeta = [f.readline().rstrip("\n").split("\t") for _ in range(n_colmeta)]
            body = pd.read_csv(f, sep="\t", header=None, dtype=str, keep_default_na=False)
            features = _features_frame(body[0], **{header[1 + j]: body[1 + j] for j in range(n_rowmeta)})
            values = _numeric(body.iloc[:, 1 + n_rowmeta:])
            info = pd.DataFrame({row[0]: row[1 + n_rowmeta:] for row in colmeta}) if colmeta else None
        else:
            header = f.readline().rstrip("\n").split("\t")
            samples = header[2:]
            body = pd.read_csv(f, sep="\t", header=None, dtype=str, keep_default_na=False)
            features = _features_frame(body[0], Description=body[1])
            values = _numeric(body.iloc[:, 2:])
            info = None
    return OmicsData(values.T, samples, features, info, "gct", {"version": version[:4]})


def _series_value(text: str) -> str:
    return text.strip().strip('"')


def read_series_matrix(path: Path) -> OmicsData:
    """GEO series matrix: !Sample_ lines become the sample table, the table between
    !series_matrix_table_begin/end the matrix (empty for many RNA-seq series)."""
    sample_lines: list[list[str]] = []
    table_lines: list[str] = []
    in_table = False
    with _open_text(path) as f:
        for line in f:
            if line.startswith("!series_matrix_table_begin"):
                in_table = True
            elif line.startswith("!series_matrix_table_end"):
                in_table = False
            elif in_table:
                table_lines.append(line)
            elif line.startswith("!Sample_"):
                sample_lines.append(line.rstrip("\n").split("\t"))
    info: dict[str, list[str]] = {}
    for row in sample_lines:
        key = row[0][len("!Sample_"):]
        values = [_series_value(v) for v in row[1:]]
        if key.startswith("characteristics") and all(": " in v or not v for v in values):
            sub = values[0].split(": ", 1)[0] if values and ": " in values[0] else key
            info[sub] = [v.split(": ", 1)[1] if ": " in v else "" for v in values]
        elif key not in info:
            info[key] = values
    if table_lines:
        table = pd.read_csv(io.StringIO("".join(table_lines)), sep="\t", dtype=str, keep_default_na=False)
        table.columns = [_series_value(c) for c in table.columns]
        samples = list(table.columns[1:])
        features = _features_frame(table.iloc[:, 0].map(_series_value))
        values = _numeric(table.iloc[:, 1:]).T
    else:
        samples = info.get("geo_accession", [])
        features = _features_frame([])
        values = np.zeros((len(samples), 0))
    sample_info = pd.DataFrame(info) if info else None
    return OmicsData(values, samples, features, sample_info, "series_matrix", {})


def read_featurecounts(path: Path) -> OmicsData:
    with _open_text(path) as f:
        f.readline()  # "# Program:featureCounts ..." (holds file paths: not kept)
        table = pd.read_csv(f, sep="\t", dtype=str, keep_default_na=False)
    annotation = [c for c in ("Geneid", "Chr", "Start", "End", "Strand", "Length") if c in table.columns]
    samples = [c for c in table.columns if c not in annotation]
    features = table[annotation].rename(columns={"Geneid": "id"})
    return OmicsData(_numeric(table[samples]).T, samples, features, None, "featurecounts", {"annotation": annotation})


def _find_mtx(root: Path) -> Path | None:
    for mtx in sorted(root.rglob("matrix.mtx*")):
        folder = mtx.parent
        has_features = any((folder / n).exists() for n in ("features.tsv", "features.tsv.gz", "genes.tsv", "genes.tsv.gz"))
        has_barcodes = any((folder / n).exists() for n in ("barcodes.tsv", "barcodes.tsv.gz"))
        if has_features and has_barcodes:
            return folder
    return None


def _extract(archive: Path, dest: Path) -> Path:
    name = archive.name.lower()
    if name.endswith(".zip"):
        with zipfile.ZipFile(archive) as z:
            for member in z.namelist():
                if member.startswith("/") or ".." in Path(member).parts:
                    raise OmicsFormatError(f"unsafe path in archive: {member}")
            z.extractall(dest)
    else:
        with tarfile.open(archive) as t:
            t.extractall(dest, filter="data")
    return dest


def read_mtx(path: Path) -> OmicsData:
    """10x Matrix Market: matrix.mtx (features x barcodes) with features/genes.tsv and barcodes.tsv."""
    tmp = None
    if path.is_dir():
        folder = _find_mtx(path)
    elif path.name.lower().endswith((".mtx", ".mtx.gz")):
        folder = path.parent
    else:
        tmp = tempfile.TemporaryDirectory()
        folder = _find_mtx(_extract(path, Path(tmp.name)))
    if folder is None:
        raise OmicsFormatError("no matrix.mtx with features.tsv (or genes.tsv) and barcodes.tsv found")
    try:
        def find(*names):
            return next(folder / n for n in names if (folder / n).exists())
        mtx = find("matrix.mtx.gz", "matrix.mtx")
        features_file = find("features.tsv.gz", "features.tsv", "genes.tsv.gz", "genes.tsv")
        barcodes = find("barcodes.tsv.gz", "barcodes.tsv")
        with (gzip.open(mtx) if _is_gz(mtx) else open(mtx, "rb")) as f:
            try:
                raw = scipy.io.mmread(f, spmatrix=False)  # scipy >= 1.12
            except TypeError:
                raw = scipy.io.mmread(f)
            matrix = sp.csr_matrix(raw.T, dtype=float)
        with _open_text(features_file) as f:
            feats = pd.read_csv(f, sep="\t", header=None, dtype=str, keep_default_na=False)
        with _open_text(barcodes) as f:
            cells = [line.strip() for line in f if line.strip()]
        names = ["id", "name", "feature_type"][: feats.shape[1]]
        features = feats.iloc[:, :3].set_axis(names, axis=1)
        v3 = features_file.name.startswith("features")
        return OmicsData(matrix, cells, features, None, "mtx", {"v3": v3})
    finally:
        if tmp:
            tmp.cleanup()


def _h5py():
    try:
        import h5py
        return h5py
    except ImportError as e:
        raise OmicsFormatError("HDF5 formats need h5py: pip install 'sockpuppet[omics]'") from e


def _strings(dataset) -> list[str]:
    return [x.decode() if isinstance(x, bytes) else str(x) for x in dataset[()]]


def read_10x_h5(path: Path) -> OmicsData:
    h5py = _h5py()
    with h5py.File(path, "r") as f:
        if "matrix" in f:  # Cell Ranger 3+
            g = f["matrix"]
            ids, names = _strings(g["features/id"]), _strings(g["features/name"])
            types = _strings(g["features/feature_type"]) if "features/feature_type" in g else ["Gene Expression"] * len(ids)
            genome = _strings(g["features/genome"]) if "features/genome" in g else None
            meta = {"v3": True, "genome": genome[0] if genome else ""}
        else:  # Cell Ranger 2: one group per genome
            genome_name = next(iter(f.keys()))
            g = f[genome_name]
            ids, names = _strings(g["genes"]), _strings(g["gene_names"])
            types, meta = ["Gene Expression"] * len(ids), {"v3": False, "genome": genome_name}
        n_features, n_cells = (int(x) for x in g["shape"][()])
        matrix = sp.csc_matrix((g["data"][()], g["indices"][()], g["indptr"][()]), shape=(n_features, n_cells))
        cells = _strings(g["barcodes"])
    features = _features_frame(ids, name=names, feature_type=types)
    return OmicsData(sp.csr_matrix(matrix.T, dtype=float), cells, features, None, "10x_h5", meta)


def _read_h5_dataframe(group) -> pd.DataFrame:
    """An AnnData obs/var group (encoding "dataframe"), or a legacy compound dataset."""
    if not hasattr(group, "keys"):  # anndata < 0.7 stored a structured array
        arr = group[()]
        return pd.DataFrame({n: [x.decode() if isinstance(x, bytes) else x for x in arr[n]] for n in arr.dtype.names})
    index_name = group.attrs.get("_index", "_index")
    index_name = index_name.decode() if isinstance(index_name, bytes) else index_name
    order = [c.decode() if isinstance(c, bytes) else str(c) for c in group.attrs.get("column-order", [])]
    out = {"_index": [str(v) for v in _h5_column(group[index_name])]}
    for col in order:
        out[col] = _h5_column(group[col])
    return pd.DataFrame(out)


def _h5_column(item) -> list:
    """One AnnData column, whatever its encoding: plain array, string array, categorical
    (codes + categories), or nullable (values + mask; anndata >= 0.10 uses this for strings)."""
    if hasattr(item, "keys"):
        if "categories" in item:
            cats = _h5_column(item["categories"])
            return [cats[c] if c >= 0 else None for c in item["codes"][()]]
        if "values" in item:
            values = _h5_column(item["values"])
            mask = item["mask"][()] if "mask" in item else np.zeros(len(values), bool)
            return [None if m else v for v, m in zip(values, mask)]
        raise OmicsFormatError(f"unsupported AnnData column encoding: {dict(item.attrs)}")
    return [v.decode() if isinstance(v, bytes) else v for v in item[()]]


def _read_h5_matrix(item):
    if hasattr(item, "keys"):  # sparse group
        enc = item.attrs.get("encoding-type", item.attrs.get("h5sparse_format", "csr"))
        enc = enc.decode() if isinstance(enc, bytes) else enc
        shape = tuple(int(x) for x in item.attrs["shape"])
        parts = (item["data"][()], item["indices"][()], item["indptr"][()])
        m = sp.csc_matrix(parts, shape=shape) if "csc" in enc else sp.csr_matrix(parts, shape=shape)
        return sp.csr_matrix(m, dtype=float)
    return np.asarray(item[()], dtype=float)


def read_h5ad(path: Path) -> OmicsData:
    h5py = _h5py()
    with h5py.File(path, "r") as f:
        values = _read_h5_matrix(f["X"])
        obs, var = _read_h5_dataframe(f["obs"]), _read_h5_dataframe(f["var"])
    cells = obs.pop("_index").astype(str).tolist()
    features = var.rename(columns={"_index": "id"})
    features = features.astype(object).where(features.notna(), None)
    info = obs.astype(object).where(obs.notna(), None) if obs.shape[1] else None
    return OmicsData(values, cells, features, info, "h5ad", {})


def read_loom(path: Path) -> OmicsData:
    h5py = _h5py()
    with h5py.File(path, "r") as f:
        matrix = np.asarray(f["matrix"][()], dtype=float)  # genes x cells
        rows = {k: _strings(v) if v.dtype.kind in "SOU" else list(v[()]) for k, v in f["row_attrs"].items()}
        cols = {k: _strings(v) if v.dtype.kind in "SOU" else list(v[()]) for k, v in f["col_attrs"].items()}
    gene_key = next((k for k in ("Gene", "gene_ids", "Accession") if k in rows), next(iter(rows), None))
    cell_key = next((k for k in ("CellID", "obs_names", "cell_id") if k in cols), next(iter(cols), None))
    ids = rows.pop(gene_key) if gene_key else [str(i) for i in range(matrix.shape[0])]
    cells = [str(c) for c in cols.pop(cell_key)] if cell_key else [str(i) for i in range(matrix.shape[1])]
    features = _features_frame(ids, **rows)
    info = pd.DataFrame({k: [str(x) for x in v] for k, v in cols.items()}) if cols else None
    return OmicsData(matrix.T, cells, features, info, "loom", {"gene_key": gene_key or "Gene", "cell_key": cell_key or "CellID"})


def _sample_name(path: Path) -> str:
    """quant.sf / abundance.tsv are named per folder; other files by their stem."""
    if path.name in ("quant.sf", "quant.genes.sf", "abundance.tsv"):
        return path.parent.name
    name = path.name
    for suffix in (".gz", ".txt", ".tsv", ".counts", ".count", ".htseq", ".genes.results", ".isoforms.results", ".sf"):
        if name.lower().endswith(suffix):
            name = name[: -len(suffix)]
    return name


def read_htseq(path: Path) -> OmicsData:
    with _open_text(path) as f:
        table = pd.read_csv(f, sep="\t", header=None, names=["id", "count"], dtype=str, keep_default_na=False)
    special = table["id"].str.startswith("__")
    counts = pd.to_numeric(table["count"], errors="coerce").to_numpy(float)
    extra = dict(zip(table.loc[special, "id"], counts[special.to_numpy()]))
    total = counts[~special.to_numpy()].sum()
    meta = {"special": {k: v / max(total, 1.0) for k, v in extra.items()}}  # as shares of assigned reads
    return OmicsData(counts[~special.to_numpy()][None, :], [_sample_name(path)],
                     table.loc[~special, ["id"]].reset_index(drop=True), None, "htseq", meta)


def read_quant(path: Path) -> OmicsData:
    fmt = sniff(path)
    id_col, value_col, annotation = QUANT_COLUMNS[fmt]
    with _open_text(path) as f:
        table = pd.read_csv(f, sep="\t", dtype=str, keep_default_na=False)
    features = table[[id_col] + [c for c in annotation if c in table.columns]].rename(columns={id_col: "id"})
    values = pd.to_numeric(table[value_col], errors="coerce").to_numpy(float)[None, :]
    return OmicsData(values, [_sample_name(path)], features, None, fmt, {"columns": list(table.columns)})


def merge_samples(parts: list[OmicsData]) -> OmicsData:
    """Per-sample quantification files of one format -> one matrix (features matched by ID)."""
    if not parts:
        raise OmicsFormatError("nothing to merge")
    fmt = parts[0].fmt
    if any(p.fmt != fmt for p in parts):
        raise OmicsFormatError("per-sample files of different formats can't be merged")
    ids = parts[0].features["id"]
    rows = []
    for p in parts:
        if not p.features["id"].equals(ids):
            order = pd.Index(p.features["id"]).get_indexer(ids)
            if (order < 0).any():
                raise OmicsFormatError(f"sample {p.samples[0]} lists different features")
            rows.append(np.asarray(p.values)[0, order])
        else:
            rows.append(np.asarray(p.values)[0])
    names = [p.samples[0] for p in parts]
    if len(set(names)) < len(names):  # quant.sf files from folders with clashing names
        names = [f"{n}_{i + 1}" for i, n in enumerate(names)]
    meta = dict(parts[0].meta)
    if fmt == "htseq":
        keys = parts[0].meta.get("special", {}).keys()
        meta["special"] = {k: float(np.mean([p.meta.get("special", {}).get(k, 0) for p in parts])) for k in keys}
    return OmicsData(np.vstack(rows), names, parts[0].features.copy(), None, fmt, meta)


# --- writers ----------------------------------------------------------------------

def _fmt_values(values: np.ndarray, counts: bool, decimals: int = 4) -> pd.DataFrame:
    if counts:
        return pd.DataFrame(np.round(values).astype(np.int64))
    return pd.DataFrame(np.round(values, decimals))


def write_omics(data: OmicsData, path: str | Path, fmt: str | None = None, counts: bool | None = None) -> Path:
    path = Path(path)
    fmt = fmt or data.fmt
    counts = data.is_counts() if counts is None else counts
    writers = {"gct": write_gct, "series_matrix": write_series_matrix, "featurecounts": write_featurecounts,
               "mtx": write_mtx, "10x_h5": write_10x_h5, "h5ad": write_h5ad, "loom": write_loom,
               "htseq": write_quant_zip, "salmon": write_quant_zip, "kallisto": write_quant_zip, "rsem": write_quant_zip}
    if fmt not in writers:
        raise OmicsFormatError(f"can't write {fmt}")
    writers[fmt](replace(data, fmt=fmt), path, counts)
    return path


def _open_out(path: Path):
    return io.TextIOWrapper(gzip.open(path, "wb"), encoding="utf-8") if path.suffix == ".gz" else open(path, "w")


def write_gct(data: OmicsData, path: Path, counts: bool):
    values = _fmt_values(data.dense().T, counts)
    desc = data.features["Description"] if "Description" in data.features else data.features.get("name", data.features["id"])
    with _open_out(path) as f:
        info = data.sample_info
        if info is not None and info.shape[1]:
            f.write("#1.3\n")
            f.write(f"{values.shape[0]}\t{values.shape[1]}\t1\t{info.shape[1]}\n")
            f.write("\t".join(["id", "Description", *data.samples]) + "\n")
            for col in info.columns:
                f.write("\t".join([str(col), "NA", *["" if v is None else str(v) for v in info[col]]]) + "\n")
        else:
            f.write("#1.2\n")
            f.write(f"{values.shape[0]}\t{values.shape[1]}\n")
            f.write("\t".join(["Name", "Description", *data.samples]) + "\n")
        body = pd.concat([data.features["id"].reset_index(drop=True), pd.Series(desc).fillna("na").reset_index(drop=True),
                          values], axis=1)
        body.to_csv(f, sep="\t", header=False, index=False)


def write_series_matrix(data: OmicsData, path: Path, counts: bool):
    """Same layout as GEO's, with no study-level text (titles and contacts can identify people)."""
    q = lambda v: f'"{"" if v is None else v}"'  # noqa: E731
    with _open_out(path) as f:
        f.write('!Series_title\t"Sock Puppet puppet"\n')
        f.write('!Series_summary\t"Synthetic data generated by Sock Puppet; no real samples."\n')
        info = data.sample_info if data.sample_info is not None else pd.DataFrame(index=range(len(data.samples)))
        known = {"title", "geo_accession", "source_name_ch1", "organism_ch1", "platform_id"}
        for col in info.columns:
            if col in known:
                f.write("\t".join([f"!Sample_{col}", *(q(v) for v in info[col])]) + "\n")
        for col in info.columns:
            if col not in known:
                f.write("\t".join(["!Sample_characteristics_ch1", *(q(f"{col}: {v}") for v in info[col])]) + "\n")
        f.write("!series_matrix_table_begin\n")
        if data.shape[1]:
            f.write("\t".join([q("ID_REF"), *(q(s) for s in data.samples)]) + "\n")
            values = _fmt_values(data.dense().T, counts)
            body = pd.concat([data.features["id"].map(q).reset_index(drop=True), values], axis=1)
            body.to_csv(f, sep="\t", header=False, index=False, quoting=3)
        f.write("!series_matrix_table_end\n")


def write_featurecounts(data: OmicsData, path: Path, counts: bool):
    with _open_out(path) as f:
        f.write("# Program:featureCounts; synthetic counts generated by Sock Puppet\n")
        annotation = data.features.rename(columns={"id": "Geneid"}).reset_index(drop=True)
        values = _fmt_values(data.dense().T, counts).set_axis(data.samples, axis=1)
        pd.concat([annotation, values], axis=1).to_csv(f, sep="\t", index=False)


def write_mtx(data: OmicsData, path: Path, counts: bool):
    v3 = data.meta.get("v3", True)
    matrix = sp.csr_matrix(data.values if data.sparse else sp.csr_matrix(data.dense())).T.tocoo()
    folder = "filtered_feature_bc_matrix" if v3 else "filtered_gene_bc_matrices"
    feats = data.features.copy()
    if "name" not in feats:
        feats["name"] = feats["id"]
    if v3 and "feature_type" not in feats:
        feats["feature_type"] = "Gene Expression"
    cols = ["id", "name", "feature_type"] if v3 else ["id", "name"]
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        buf = io.BytesIO()
        scipy.io.mmwrite(buf, matrix, field="integer" if counts else "real")
        z.writestr(f"{folder}/matrix.mtx" + (".gz" if v3 else ""), gzip.compress(buf.getvalue()) if v3 else buf.getvalue())
        tsv = feats[cols].to_csv(sep="\t", header=False, index=False).encode()
        z.writestr(f"{folder}/{'features' if v3 else 'genes'}.tsv" + (".gz" if v3 else ""), gzip.compress(tsv) if v3 else tsv)
        bc = ("\n".join(data.samples) + "\n").encode()
        z.writestr(f"{folder}/barcodes.tsv" + (".gz" if v3 else ""), gzip.compress(bc) if v3 else bc)


def _str_dataset(group, name, values):
    h5py = _h5py()
    ds = group.create_dataset(name, data=np.array([("" if v is None else str(v)) for v in values], dtype=object),
                              dtype=h5py.string_dtype())
    return ds


def write_10x_h5(data: OmicsData, path: Path, counts: bool):
    h5py = _h5py()
    m = sp.csc_matrix((data.values if data.sparse else sp.csr_matrix(data.dense())).T)
    feats = data.features
    with h5py.File(path, "w") as f:
        g = f.create_group("matrix")
        g.create_dataset("data", data=m.data.astype(np.int32 if counts else np.float32), compression="gzip")
        g.create_dataset("indices", data=m.indices.astype(np.int64), compression="gzip")
        g.create_dataset("indptr", data=m.indptr.astype(np.int64))
        g.create_dataset("shape", data=np.array(m.shape, dtype=np.int32))
        g.create_dataset("barcodes", data=np.array(data.samples, dtype="S"))
        fg = g.create_group("features")
        fg.create_dataset("id", data=np.array(feats["id"].astype(str), dtype="S"))
        fg.create_dataset("name", data=np.array(feats.get("name", feats["id"]).astype(str), dtype="S"))
        fg.create_dataset("feature_type", data=np.array(feats.get("feature_type", pd.Series(["Gene Expression"] * len(feats))).astype(str), dtype="S"))
        fg.create_dataset("genome", data=np.array([data.meta.get("genome", "")] * len(feats), dtype="S"))
        fg.create_dataset("_all_tag_keys", data=np.array(["genome"], dtype="S"))


def _write_h5_dataframe(group, frame: pd.DataFrame, index: list[str]):
    group.attrs["encoding-type"] = "dataframe"
    group.attrs["encoding-version"] = "0.2.0"
    group.attrs["_index"] = "_index"
    columns = [c for c in frame.columns]
    group.attrs["column-order"] = np.array(columns, dtype=object) if columns else np.array([], dtype="S")
    ds = _str_dataset(group, "_index", index)
    ds.attrs["encoding-type"] = "string-array"
    ds.attrs["encoding-version"] = "0.2.0"
    for col in columns:
        values = frame[col]
        numeric = pd.to_numeric(values, errors="coerce")
        if values.notna().any() and numeric.notna().sum() == values.notna().sum():
            ds = group.create_dataset(col, data=numeric.to_numpy(float))
            ds.attrs["encoding-type"] = "array"
            ds.attrs["encoding-version"] = "0.2.0"
        else:
            ds = _str_dataset(group, col, values.tolist())
            ds.attrs["encoding-type"] = "string-array"
            ds.attrs["encoding-version"] = "0.2.0"


def _empty_dict(f, name):
    g = f.create_group(name)
    g.attrs["encoding-type"] = "dict"
    g.attrs["encoding-version"] = "0.1.0"


def write_h5ad(data: OmicsData, path: Path, counts: bool):
    h5py = _h5py()
    with h5py.File(path, "w") as f:
        f.attrs["encoding-type"] = "anndata"
        f.attrs["encoding-version"] = "0.1.0"
        if data.sparse:
            m = sp.csr_matrix(data.values)
            g = f.create_group("X")
            g.attrs["encoding-type"] = "csr_matrix"
            g.attrs["encoding-version"] = "0.1.0"
            g.attrs["shape"] = np.array(m.shape)
            g.create_dataset("data", data=m.data.astype(np.float32), compression="gzip")
            g.create_dataset("indices", data=m.indices.astype(np.int32), compression="gzip")
            g.create_dataset("indptr", data=m.indptr.astype(np.int64))
        else:
            ds = f.create_dataset("X", data=data.dense().astype(np.float32), compression="gzip")
            ds.attrs["encoding-type"] = "array"
            ds.attrs["encoding-version"] = "0.2.0"
        info = data.sample_info if data.sample_info is not None else pd.DataFrame(index=range(len(data.samples)))
        _write_h5_dataframe(f.create_group("obs"), info.reset_index(drop=True), data.samples)
        var = data.features.drop(columns=["id"])
        _write_h5_dataframe(f.create_group("var"), var.reset_index(drop=True), data.features["id"].astype(str).tolist())
        for name in ("obsm", "varm", "obsp", "varp", "layers", "uns"):
            _empty_dict(f, name)


def write_loom(data: OmicsData, path: Path, counts: bool):
    h5py = _h5py()
    gene_key, cell_key = data.meta.get("gene_key", "Gene"), data.meta.get("cell_key", "CellID")
    with h5py.File(path, "w") as f:
        f.create_dataset("matrix", data=data.dense().T.astype(np.float32), compression="gzip", chunks=True)
        f.create_group("layers")
        rows = f.create_group("row_attrs")
        _str_dataset(rows, gene_key, data.features["id"])
        for col in data.features.columns[1:]:
            _str_dataset(rows, col, data.features[col])
        cols = f.create_group("col_attrs")
        _str_dataset(cols, cell_key, data.samples)
        if data.sample_info is not None:
            for col in data.sample_info.columns:
                _str_dataset(cols, col, data.sample_info[col])
        f.create_group("row_graphs")
        f.create_group("col_graphs")
        attrs = f.create_group("attrs")
        attrs.create_dataset("LOOM_SPEC_VERSION", data="3.0.0", dtype=h5py.string_dtype())


def _quant_frame(data: OmicsData, j: int, values: np.ndarray, counts: bool) -> str:
    fmt = data.fmt
    feats = data.features
    if fmt == "htseq":
        v = np.round(values).astype(np.int64)
        lines = [f"{i}\t{c}" for i, c in zip(feats["id"], v)]
        total = v.sum()
        lines += [f"{k}\t{int(round(share * total))}" for k, share in data.meta.get("special", {}).items()]
        return "\n".join(lines) + "\n"
    id_col, value_col, annotation = QUANT_COLUMNS[fmt]
    eff_col = {"salmon": "EffectiveLength", "kallisto": "eff_length", "rsem": "effective_length"}[fmt]
    eff = pd.to_numeric(feats.get(eff_col, pd.Series(np.ones(len(feats)))), errors="coerce").fillna(1).to_numpy(float)
    rate = np.where(eff > 0, values / np.maximum(eff, 1e-9), 0)
    tpm = rate / max(rate.sum(), 1e-12) * 1e6
    table = feats.rename(columns={"id": id_col}).copy()
    table[value_col] = np.round(values, 3)
    tpm_col = {"salmon": "TPM", "kallisto": "tpm", "rsem": "TPM"}[fmt]
    table[tpm_col] = np.round(tpm, 4)
    if fmt == "rsem":
        table["FPKM"] = np.round(rate / max(values.sum(), 1e-12) * 1e9, 4)
    order = [c for c in data.meta.get("columns", table.columns) if c in table.columns]
    return table[order].to_csv(sep="\t", index=False)


def write_quant_zip(data: OmicsData, path: Path, counts: bool):
    dense = data.dense()
    filename = {"salmon": "quant.sf", "kallisto": "abundance.tsv"}
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for j, sample in enumerate(data.samples):
            text = _quant_frame(data, j, dense[j], counts)
            name = f"{sample}/{filename[data.fmt]}" if data.fmt in filename else \
                f"{sample}.{'counts.txt' if data.fmt == 'htseq' else 'genes.results'}"
            z.writestr(name, text)


# --- tables <-> OmicsData ---------------------------------------------------------

def to_frame(data: OmicsData, orientation: str = "rows") -> pd.DataFrame:
    """A genes x samples (orientation "rows") or samples x genes table, as text."""
    values = data.dense()
    counts = data.is_counts()
    block = _fmt_values(values.T if orientation == "rows" else values, counts)
    if orientation == "rows":
        block.columns = data.samples
        return pd.concat([data.features.reset_index(drop=True), block], axis=1).astype(str)
    block.columns = data.features["id"].astype(str).tolist()
    front = pd.DataFrame({"sample": data.samples})
    if data.sample_info is not None:
        front = pd.concat([front, data.sample_info.reset_index(drop=True)], axis=1)
    return pd.concat([front, block], axis=1).astype(str)
