"""Every supported format: read, puppet, write, read back; plus bundles and conversions."""

import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from sockpuppet.cli import main
from sockpuppet.datasets import (as_omics, as_table, default_output_name, detect_links, load, load_many, make,
                                 make_bundle, output_formats, save)
from sockpuppet.io import UnsupportedData, read_table
from sockpuppet.omics import default_omics_config, make_omics_puppet
from sockpuppet.omics_io import EXTENSIONS, OMICS_FORMATS, QUANT_FORMATS, OmicsData, merge_samples, read_omics, sniff, \
    write_omics

KEY = b"k" * 32
FIXTURES = Path(__file__).parent / "fixtures"
QUANT_META = {
    "salmon": ["Name", "Length", "EffectiveLength", "TPM", "NumReads"],
    "kallisto": ["target_id", "length", "eff_length", "est_counts", "tpm"],
    "rsem": ["gene_id", "transcript_id(s)", "length", "effective_length", "expected_count", "TPM", "FPKM"],
}


def counts(n=40, k=300, seed=0):
    rng = np.random.default_rng(seed)
    mean = rng.gamma(0.5, 40, k)
    return rng.negative_binomial(3, 3 / (3 + mean[None, :] * rng.lognormal(0, .3, (n, 1)))).astype(float)


def dataset(fmt, n=40, k=300):
    """A synthetic OmicsData shaped like `fmt` files."""
    rng = np.random.default_rng(1)
    x = counts(n, k)
    ids = [f"ENSG{i:011d}" for i in range(k)]
    feats = {
        "gct": pd.DataFrame({"id": ids, "Description": [f"GENE{i}" for i in range(k)]}),
        "featurecounts": pd.DataFrame({"id": ids, "Chr": "chr1", "Start": "1", "End": "900", "Strand": "+", "Length": "900"}),
        "salmon": pd.DataFrame({"id": ids, "Length": "1500", "EffectiveLength": "1300.5"}),
        "kallisto": pd.DataFrame({"id": ids, "length": "1500", "eff_length": "1300.5"}),
        "rsem": pd.DataFrame({"id": ids, "transcript_id(s)": "T1", "length": "1500", "effective_length": "1300.5"}),
        "htseq": pd.DataFrame({"id": ids}),
    }.get(fmt, pd.DataFrame({"id": ids, "name": [f"GENE{i}" for i in range(k)]}))
    sparse = fmt in ("mtx", "10x_h5", "h5ad")
    names = ["".join(rng.choice(list("ACGT"), 16)) + "-1" for _ in range(n)] if sparse else [f"S{i:03d}" for i in range(n)]
    info = pd.DataFrame({"condition": rng.choice(["ctrl", "treat"], n), "age": rng.integers(20, 80, n).astype(str)}) \
        if fmt in ("h5ad", "loom", "series_matrix", "gct") else None
    meta = {"special": {"__no_feature": 0.05, "__ambiguous": 0.01}} if fmt == "htseq" else {"columns": QUANT_META.get(fmt, [])}
    return OmicsData(sp.csr_matrix(x) if sparse else x, names, feats, info, fmt, meta), x


def read_back(path, fmt, tmp):
    if fmt in QUANT_FORMATS:  # a zip with one file per sample
        folder = tmp / f"unzip-{path.stem}"
        zipfile.ZipFile(path).extractall(folder)
        return merge_samples([read_omics(p) for p in sorted(q for q in folder.rglob("*") if q.is_file())])
    assert sniff(path) == fmt
    return read_omics(path)


@pytest.mark.parametrize("fmt", OMICS_FORMATS)
def test_format_round_trip_and_puppet(tmp_path, fmt):
    data, x = dataset(fmt)
    path = tmp_path / f"real{EXTENSIONS[fmt]}"
    write_omics(data, path)
    back = read_back(path, fmt, tmp_path)
    assert back.shape == x.shape and np.allclose(back.dense(), x)
    assert back.samples == data.samples
    if data.sample_info is not None:
        assert list(back.sample_info["condition"]) == list(data.sample_info["condition"])
    config = default_omics_config(back)
    if back.sample_info is not None:
        config.matrix["group_column"] = "condition"
    result = make_omics_puppet(back, config, KEY)
    out = tmp_path / f"puppet{EXTENSIONS[fmt]}"
    write_omics(result.puppet, out)
    again = read_back(out, fmt, tmp_path)
    assert again.shape == x.shape and again.sparse == back.sparse
    # Pseudonyms are a permutation: a fake may equal another real sample's name, never its own (bar chance).
    assert sum(a == b for a, b in zip(again.samples, back.samples)) <= len(back.samples) // 10
    assert list(again.features["id"]) == list(back.features["id"])  # genes kept, in order
    if back.sample_info is not None:  # each puppet sample keeps its real counterpart's group
        assert list(again.sample_info["condition"]) == list(back.sample_info["condition"])


def test_reads_files_written_by_anndata():
    x = np.load(FIXTURES / "anndata_0.13_X.npy")
    for name, sparse in (("csr", True), ("dense", False), ("csc", True)):
        d = read_omics(FIXTURES / f"anndata_0.13_{name}.h5ad")
        assert d.sparse == sparse and np.allclose(d.dense(), x)
        assert d.samples[0] == "cell0" and list(d.features.columns) == ["id", "symbol"]
        assert set(d.sample_info["condition"]) == {"a", "b"}  # categorical column
        assert d.sample_info["depth"].astype(float).between(0, 1).all()


def test_barcodes_stay_dna_and_accessions_keep_prefix():
    data, _ = dataset("mtx")
    puppet = make_omics_puppet(data, default_omics_config(data), KEY).puppet
    assert all(set(s[:16]) <= set("ACGT") for s in puppet.samples)
    from sockpuppet.pseudonym import Pseudonymizer
    fake = Pseudonymizer(KEY).fake("GSM1480291")
    assert fake.startswith("GSM") and fake != "GSM1480291"


def test_sparse_puppet_keeps_library_sizes():
    data, x = dataset("h5ad", n=200, k=500)
    config = default_omics_config(data, fidelity="marginals")
    puppet = make_omics_puppet(data, config, KEY).puppet
    assert puppet.sparse
    real, fake = x.sum(axis=1), np.asarray(puppet.values.sum(axis=1)).ravel()
    assert abs(np.median(fake) / np.median(real) - 1) < 0.15


def test_beta_model_for_methylation():
    rng = np.random.default_rng(0)
    beta = rng.beta(2, 5, (40, 200))
    data = OmicsData(beta, [f"S{i}" for i in range(40)], pd.DataFrame({"id": [f"cg{i:08d}" for i in range(200)]}))
    config = default_omics_config(data)
    assert config.matrix["model"] == "beta"
    puppet = make_omics_puppet(data, config, KEY).puppet
    assert puppet.dense().min() >= 0 and puppet.dense().max() <= 1


def test_default_level_is_shape_under_100_samples():
    small, _ = dataset("gct", n=40)
    big, _ = dataset("h5ad", n=150, k=100)
    assert default_omics_config(small).fidelity == "shape"
    assert default_omics_config(big).fidelity == "marginals"


def test_series_matrix_without_table_is_metadata(tmp_path):
    path = tmp_path / "GSE1_series_matrix.txt"
    path.write_text('!Series_title\t"x"\n!Sample_title\t"A1"\t"B1"\t"A2"\n!Sample_geo_accession\t"GSM101"\t"GSM102"\t"GSM103"\n'
                    '!Sample_characteristics_ch1\t"tissue: liver"\t"tissue: liver"\t"tissue: kidney"\n'
                    '!Sample_contact_name\t"Jane,,Doe"\t"Jane,,Doe"\t"Jane,,Doe"\n'
                    "!series_matrix_table_begin\n!series_matrix_table_end\n")
    ds = load(path)
    assert ds.kind == "table" and list(ds.df.columns) == ["title", "geo_accession", "tissue", "contact_name"]
    assert ds.config.column("contact_name").action == "pseudonymize"  # the submitter's name
    assert output_formats(ds)[0][0] == "series_matrix"  # the source format comes first
    made = make(ds, ds.config, KEY)
    out = save(made, tmp_path / "puppet_series_matrix.txt", "series_matrix")
    back = read_omics(out)
    assert back.shape == (3, 0) and "Jane" not in out.read_text()


def test_per_sample_files_merge_from_archive(tmp_path):
    data, x = dataset("salmon", n=6, k=50)
    archive = tmp_path / "quants.zip"
    write_omics(data, archive)
    (datasets := load_many([archive]))
    assert len(datasets) == 1 and datasets[0].kind == "omics" and datasets[0].data.shape == (6, 50)
    assert np.allclose(datasets[0].data.dense(), x)


def test_tables_with_comments_feather_jsonl_and_vcf(tmp_path):
    maf = tmp_path / "muts.maf"
    maf.write_text("#version 2.4\nHugo_Symbol\tTumor_Sample_Barcode\tt_depth\n"
                   + "".join(f"TP53\tTCGA-AB-{1000 + i}-01\t{30 + i}\n" for i in range(30)))
    ds = load(maf)
    assert ds.kind == "table" and list(ds.df.columns) == ["Hugo_Symbol", "Tumor_Sample_Barcode", "t_depth"]
    made = make(ds, ds.config, KEY)
    for fmt in ("feather", "jsonl"):
        out = save(made, tmp_path / default_output_name(ds, fmt), fmt)
        assert read_table(out).shape == (30, 3)
    (tmp_path / "x.vcf").write_text("##fileformat=VCFv4.2\n")
    with pytest.raises(UnsupportedData):
        read_table(tmp_path / "x.vcf")


def test_conversions_between_table_and_omics(tmp_path):
    x = counts(12, 80)
    df = pd.DataFrame(x.T.astype(int), columns=[f"S{i}" for i in range(12)])
    df.insert(0, "gene", [f"G{i}" for i in range(80)])
    path = tmp_path / "counts.tsv"
    df.to_csv(path, sep="\t", index=False)
    ds = load(path)
    assert ds.kind == "omics" and ds.data.shape == (12, 80)
    table = as_table(ds)
    assert table.kind == "table" and table.df.shape == (80, 13)
    back = as_omics(table, "rows")
    assert back.kind == "omics" and np.allclose(back.data.dense(), x)
    made = make(ds, ds.config, KEY)
    out = save(made, tmp_path / "counts.puppet.tsv", "tsv")
    puppet = pd.read_csv(out, sep="\t")
    assert list(puppet["gene"]) == list(df["gene"]) and puppet.shape == df.shape


def test_bundle_links_by_prefix_and_keeps_joins(tmp_path):
    x = counts(8, 60)
    names = [f"MCL1-{c}_BC2CT_L00{i}" for i, c in enumerate("ABCDEFGH")]
    pd.DataFrame(np.c_[np.arange(60), x.T].astype(int), columns=["gene"] + names).to_csv(tmp_path / "counts.tsv", sep="\t", index=False)
    meta = pd.DataFrame({"title": [f"MCL1-{c}" for c in "ABCDEFGH"], "description": [f"Sample name: MCL1-{c}" for c in "ABCDEFGH"],
                         "cell": ["basal"] * 4 + ["luminal"] * 4, "age": np.arange(8).astype(str)})
    meta.to_csv(tmp_path / "meta.csv", index=False)
    datasets = load_many([tmp_path / "counts.tsv", tmp_path / "meta.csv"])
    links = detect_links(datasets)
    assert len(links) == 1 and links[0]["column"] in ("title", "description") and links[0]["matched"] == 8
    made = make_bundle(datasets, links, "cell", KEY)
    omics = next(m for m in made if m.dataset.kind == "omics").puppet
    table = next(m for m in made if m.dataset.kind == "table").puppet
    keys = table["description"].str.replace("Sample name: ", "", regex=False)
    for key, cell in zip(keys, table["cell"]):
        match = [s for s in omics.samples if s.startswith(key + "_")]
        assert len(match) == 1  # the join still works on the puppets...
        assert omics.samples.index(match[0]) < 4 if cell == "basal" else omics.samples.index(match[0]) >= 4  # ...with groups agreeing
    assert not set(keys) & {f"MCL1-{c}" for c in "ABCDEFGH"}
    assert list(table["title"]) == list(keys)  # both columns holding the key still join, the same way


def test_cli_make_and_bundle_with_omics_formats(tmp_path, isolated_home):
    data, _ = dataset("h5ad", n=60, k=120)
    src = tmp_path / "cells.h5ad"
    write_omics(data, src)
    assert main(["make", str(src), "-o", str(tmp_path / "cells.puppet.h5ad"), "--groups", "condition", "--no-report"]) == 0
    assert read_omics(tmp_path / "cells.puppet.h5ad").shape == (60, 120)
    assert main(["make", str(src), "--format", "mtx", "-o", str(tmp_path / "cells.puppet.zip"), "--no-report"]) == 0
    assert sniff(tmp_path / "cells.puppet.zip") == "mtx"
    assert main(["make", str(src), "--format", "gct", "--no-report"]) == 0  # default name next to the source
    assert (tmp_path / "cells.puppet.gct").exists()
    assert main(["bundle", str(src), str(tmp_path / "cells.puppet.gct"), "-o", str(tmp_path / "b.zip")]) == 0
    assert set(zipfile.ZipFile(tmp_path / "b.zip").namelist()) >= {"README.txt"}
    assert main(["make", str(src), "--format", "featurecounts", "-o", str(tmp_path / "x.txt"), "--no-report"]) == 0
    run = next(p for p in (isolated_home / "runs").iterdir())
    assert json.loads((run / "config.json").read_text())["matrix"]["engine"] == "omics"
