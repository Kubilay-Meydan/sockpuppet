import numpy as np
import pandas as pd
import pytest

from sockpuppet.config import ConfigError, PuppetConfig
from sockpuppet.engine import default_config, make_puppet
from sockpuppet.models import RARE_CATEGORY
from sockpuppet.pseudonym import Pseudonymizer

KEY = b"k" * 32


def build(df, **overrides):
    config, _ = default_config(df)
    for k, v in overrides.items():
        setattr(config, k, v)
    return config, make_puppet(df, config, KEY)


@pytest.mark.parametrize("fidelity", ["shape", "marginals", "joint"])
def test_puppet_has_same_shape_and_no_real_ids(patients, fidelity):
    _, r = build(patients, fidelity=fidelity)
    p = r.puppet
    assert list(p.columns) == list(patients.columns)
    assert len(p) == len(patients)
    assert not set(p["patient_id"]) & set(patients["patient_id"])
    assert p["patient_id"].is_unique
    assert p["patient_id"].str.fullmatch(r"[A-Z]{2}-\d{5}").all()


def test_no_real_rows_reproduced(patients):
    _, r = build(patients)
    real = set(map(tuple, patients.astype(str).to_numpy()))
    from sockpuppet.io import to_text_frame
    fake = set(map(tuple, to_text_frame(r.puppet, r.output_specs).astype(str).to_numpy()))
    assert not real & fake


def test_marginals_roughly_preserved(patients):
    _, r = build(patients, fidelity="marginals")
    real_age = patients["age"].astype(float)
    assert abs(r.puppet["age"].astype(float).mean() - real_age.mean()) < 5
    assert r.puppet["age"].min() >= real_age.quantile(0.01) - 1
    # Missingness carried over (10% real missing in bmi).
    assert 0.03 < r.puppet["bmi"].isna().mean() < 0.2
    # Decimal places respected.
    assert np.allclose(r.puppet["bmi"].dropna() * 10, np.round(r.puppet["bmi"].dropna() * 10))


def test_rare_category_merged(patients):
    _, r = build(patients, fidelity="shape")  # uniform levels, so the bucket shows up
    assert "creutzfeldt-jakob" not in set(r.puppet["diagnosis"])
    assert RARE_CATEGORY in set(r.puppet["diagnosis"])
    assert any("diagnosis" in w for w in r.warnings)


def test_numeric_coded_categories_stay_numeric(patients):
    _, r = build(patients)
    assert set(r.puppet["stage"].dropna()) <= {1, 2, 3, 4}


def test_dates_are_dates(patients):
    _, r = build(patients)
    d = r.puppet["visit_date"]
    assert pd.api.types.is_datetime64_any_dtype(d)
    assert (d.dt.normalize() == d).all()


def test_reproducible_with_seed(patients):
    _, a = build(patients, seed=7)
    _, b = build(patients, seed=7)
    _, c = build(patients, seed=8)
    pd.testing.assert_frame_equal(a.puppet, b.puppet)
    assert not a.puppet["age"].equals(c.puppet["age"])


def test_rename_drop_and_mapping(patients):
    config, _ = default_config(patients)
    config.column("patient_id").rename_to = "subject"
    config.column("notes").action = "drop"
    r = make_puppet(patients, config, KEY)
    assert "notes" not in r.puppet and "subject" in r.puppet
    assert r.mapping["columns"] == {"subject": "patient_id"}
    assert r.mapping["pseudonymized"] == {"subject": {"column": "patient_id", "namespace": ""}}
    back = Pseudonymizer(KEY).reveal_many(r.puppet["subject"].to_numpy())
    assert set(back) == set(patients["patient_id"])


def test_generalize(patients):
    config, _ = default_config(patients)
    config.column("age").action = "generalize"
    config.column("age").params["n_bins"] = 4
    config.column("visit_date").action = "generalize"
    r = make_puppet(patients, config, KEY)
    assert r.puppet["age"].nunique() == 4
    assert r.puppet["age"].str.match(r"^(< \d+|\[\d+, \d+\)|>= \d+)$").all()
    assert set(r.puppet["visit_date"]) <= {"2020", "2021", "2022"}


def test_more_rows_than_source(patients):
    _, r = build(patients, n_rows=500)
    assert len(r.puppet) == 500
    assert r.puppet["patient_id"].is_unique


def test_shuffled_real_columns_do_not_line_up(patients):
    config, _ = default_config(patients)
    config.column("age").action = "keep"
    config.column("bmi").action = "keep"
    r = make_puppet(patients, config, KEY)
    real_pairs = list(zip(patients["age"].astype(float), patients["bmi"]))
    assert list(zip(r.puppet["age"].astype(float), r.puppet["bmi"])) != real_pairs
    assert any("kept verbatim" in w for w in r.warnings)


def test_invalid_action_rejected(patients):
    config, _ = default_config(patients)
    config.column("notes").action = "generalize"
    with pytest.raises(ConfigError):
        make_puppet(patients, config, KEY)


def test_config_roundtrip(tmp_path, patients):
    config, _ = default_config(patients, seed=3)
    config.save(tmp_path / "c.json")
    assert PuppetConfig.load(tmp_path / "c.json") == config


def correlated(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    age = rng.integers(20, 90, n)
    fev1 = np.round(5 - 0.04 * age + rng.normal(0, 0.3, n), 2)
    smoker = np.where(rng.random(n) < (age - 20) / 100, "yes", "no")
    df = pd.DataFrame({"age": age.astype(str), "fev1": fev1.astype(str), "smoker": smoker})
    df.loc[rng.random(n) < 0.1, "fev1"] = None
    return df.astype(pd.StringDtype("pyarrow"))


def test_joint_preserves_correlation_marginals_do_not():
    df = correlated()
    real = df["age"].astype(float).corr(df["fev1"].astype(float), method="spearman")
    _, joint = build(df, fidelity="joint")
    _, marg = build(df, fidelity="marginals")
    rho = lambda p: p["age"].astype(float).corr(p["fev1"].astype(float), method="spearman")  # noqa: E731
    assert real < -0.8
    assert abs(rho(joint.puppet) - real) < 0.08
    assert abs(rho(marg.puppet)) < 0.08
    assert joint.info["copula"]["kind"] == "full"
    # Category/numeric dependence too: smokers are older.
    p = joint.puppet
    assert p.loc[p["smoker"] == "yes", "age"].mean() > p.loc[p["smoker"] == "no", "age"].mean() + 5


def test_joint_wide_table_uses_low_rank():
    rng = np.random.default_rng(0)
    n, k = 80, 700
    factor = rng.normal(size=(n, 1))
    data = factor @ rng.normal(size=(1, k)) + rng.normal(scale=0.5, size=(n, k))
    df = pd.DataFrame(np.round(data, 3), columns=[f"g{j}" for j in range(k)]).astype(str)
    config, layout = default_config(df.astype(pd.StringDtype("pyarrow")), fidelity="joint")
    config.matrix = None  # this test is about the table engine's copula, not the omics engine
    r = make_puppet(df.astype(pd.StringDtype("pyarrow")), config, KEY)
    assert r.info["copula"]["kind"] == "low-rank"
    real_c = np.corrcoef(data[:, :20], rowvar=False)
    fake_c = np.corrcoef(r.puppet.iloc[:, :20].to_numpy(float), rowvar=False)
    off = ~np.eye(20, dtype=bool)
    assert np.mean(np.abs(real_c[off] - fake_c[off])) < 0.2


def test_keep_does_not_round_stray_decimals():
    df = pd.DataFrame({"age": [str(40 + i % 50) for i in range(299)] + ["60.667"]}).astype(pd.StringDtype("pyarrow"))
    config, _ = default_config(df)
    assert config.column("age").type == "integer"
    synth = make_puppet(df, config, KEY).puppet["age"]
    assert str(synth.dtype) == "Int64"
    config.column("age").action = "keep"
    kept = make_puppet(df, config, KEY).puppet["age"]
    assert 60.667 in set(kept.astype(float))


def test_repeated_ids_keep_their_multiplicity():
    """Repeated measures: each patient appears ~3 times; puppet patients should too."""
    ids = [f"P{i:04d}" for i in range(100) for _ in range(3)]
    df = pd.DataFrame({"patient_id": ids, "visit": [str(v) for v in range(300)]}).astype(pd.StringDtype("pyarrow"))
    config, _ = default_config(df)
    for action in ("synthesize", "pseudonymize"):
        config.column("patient_id").action = action
        config.n_rows = 900
        out = make_puppet(df, config, KEY).puppet["patient_id"]
        per_id = out.value_counts()
        assert 2.5 < per_id.mean() < 3.5, (action, per_id.mean())


def test_headerless_sample_codes_are_ids():
    codes = [str(1000025 + i * 7919) for i in range(200)] + ["1000025"] * 20
    spec = infer_column_from_values(codes)
    assert spec.type == "id"


def infer_column_from_values(values):
    from sockpuppet.infer import infer_column
    return infer_column(pd.Series(values, name="column_1", dtype=object))


def test_discrete_scale_spikes_survive():
    """Ordinal 1-10 scores piled at 1 (breast cancer Wisconsin): noise must not smear them."""
    rng = np.random.default_rng(0)
    vals = rng.choice(np.arange(1, 11), 2000, p=[.59, .04, .04, .03, .04, .01, .01, .03, .02, .19])
    df = pd.DataFrame({"score": vals.astype(str), "other": rng.integers(1, 11, 2000).astype(str)}).astype(pd.StringDtype("pyarrow"))
    for fidelity in ("marginals", "joint"):
        _, r = build(df, fidelity=fidelity)
        share_1 = (r.puppet["score"] == 1).mean()
        assert 0.53 < share_1 < 0.65, (fidelity, share_1)
