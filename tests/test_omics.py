import numpy as np
import pandas as pd

from sockpuppet.engine import default_config, make_puppet
from sockpuppet.pseudonym import Pseudonymizer
from sockpuppet.report import build_report, render_html, summary_text

KEY = b"k" * 32
STRING = pd.StringDtype("pyarrow")


def counts(n_genes=800, n_per_group=10, seed=0):
    """Two groups; the first 50 genes are 8x higher in group B."""
    rng = np.random.default_rng(seed)
    base = rng.gamma(0.6, 80, n_genes)
    groups = ["A"] * n_per_group + ["B"] * n_per_group
    effect = np.ones(n_genes)
    effect[:50] = 8
    lib = rng.lognormal(0, 0.25, len(groups))
    mean = np.array([base * (effect if g == "B" else 1) * s for g, s in zip(groups, lib)])
    x = rng.negative_binomial(5, 5 / (5 + mean))
    return x, groups


def genes_by_samples():
    x, groups = counts()
    df = pd.DataFrame(x.T, columns=[f"S{i:03d}" for i in range(x.shape[0])])
    df.insert(0, "Length", np.arange(1000, 1000 + x.shape[1]))
    df.insert(0, "gene_id", [f"ENSG{i:011d}" for i in range(x.shape[1])])
    return df.astype(str).astype(STRING), groups


def test_genes_by_samples_matrix():
    df, groups = genes_by_samples()
    config, layout = default_config(df)
    m = config.matrix
    assert m["engine"] == "omics" and m["features_axis"] == "rows" and m["model"] == "negative_binomial"
    assert m["annotation_columns"] == ["gene_id", "Length"]
    assert config.fidelity == "shape"  # 20 samples: gene-specific parameters off by default
    config.fidelity = "marginals"
    m["groups"] = dict(zip([c for c in df.columns if c.startswith("S")], groups))
    r = make_puppet(df, config, KEY)
    p = r.puppet
    assert p.shape == df.shape
    assert list(p["gene_id"]) == list(df["gene_id"])  # genes stay in order
    samples = [c for c in p.columns if c not in ("gene_id", "Length")]
    real_samples = [c for c in df.columns if c.startswith("S")]
    assert set(samples).isdisjoint(real_samples)
    assert list(Pseudonymizer(KEY).reveal_many(samples)) == real_samples  # same pseudonyms as a metadata table
    a, b = p[samples[:10]].to_numpy(float), p[samples[10:]].to_numpy(float)
    fold = b[:50].mean() / a[:50].mean()
    assert 4 < fold < 16  # the group difference survives
    assert not r.warnings  # 10 samples per group: no small-group warning


def test_samples_by_genes_matrix_with_group_column():
    x, groups = counts()
    df = pd.DataFrame(x, columns=[f"ENSG{i:011d}" for i in range(x.shape[1])])
    df.insert(0, "condition", groups)
    df.insert(0, "sample_id", [f"PT-{i:04d}" for i in range(len(groups))])
    df = df.astype(str).astype(STRING)
    config, _ = default_config(df)
    m = config.matrix
    assert m["features_axis"] == "columns" and m["group_column"] == "condition"
    assert m["annotation_columns"] == ["sample_id", "condition"]
    p = make_puppet(df, config, KEY).puppet
    assert p.shape == df.shape and list(p["condition"]) == groups
    assert set(p["sample_id"]).isdisjoint(df["sample_id"])


def test_matrix_report_low_risk_without_rank_and_flags_tiny_groups():
    df, groups = genes_by_samples()
    config, _ = default_config(df)
    rep = build_report(df, make_puppet(df, config, KEY).puppet, config, KEY)
    assert rep["kind"] == "matrix"
    assert rep["privacy"]["status"] == "good", summary_text(rep)  # shape: genes decoupled
    assert rep["fidelity"]["distribution_mean_correlation"] > 0.95
    assert rep["fidelity"]["gene_mean_correlation"] < 0.5
    assert "<svg" in render_html(rep, "test")
    # Gene-specific parameters from 10 training samples per split identify them...
    config.fidelity = "marginals"
    rep = build_report(df, make_puppet(df, config, KEY).puppet, config, KEY)
    assert rep["privacy"]["evaluation"]["memorization"]["closer_to_train_share"] > 0.7
    # ...and so do group means of two samples.
    tiny = {c: f"g{i // 2}" for i, c in enumerate(c for c in df.columns if c.startswith("S"))}
    config.matrix["groups"] = tiny
    r = make_puppet(df, config, KEY)
    assert any("fewer than 5 samples" in w for w in r.warnings)
    rep = build_report(df, r.puppet, config, KEY)
    assert rep["privacy"]["evaluation"]["memorization"]["closer_to_train_share"] > 0.7


def test_ordinary_wide_numeric_table_is_not_a_matrix():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.integers(1, 11, (300, 11)), columns=[f"column_{i + 1}" for i in range(11)])
    config, layout = default_config(df.astype(str).astype(STRING))
    assert config.matrix is None and layout["kind"] == "table"
