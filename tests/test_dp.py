"""Differential privacy (dp.py): accounting, person-level sensitivity, which labels may be
released, and that puppets made under DP still work (joins, dates, report)."""
import math

import numpy as np
import pandas as pd
import pytest

from sockpuppet import dp
from sockpuppet.config import ConfigError, PuppetConfig
from sockpuppet.datasets import load_many, make_bundle
from sockpuppet.engine import default_config, make_puppet
from sockpuppet.report import build_report

KEY = bytes(range(64))
STRING = pd.StringDtype("pyarrow")


def visits(n_subjects=300, seed=0) -> pd.DataFrame:
    """Several rows per subject, like an SDTM findings domain."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_subjects):
        for v in range(int(rng.integers(1, 8))):
            rows.append({"USUBJID": f"01-701-{1000 + i}", "VISITNUM": str(v + 1),
                         "VSORRES": f"{rng.normal(120, 15):.0f}", "VSDTC": f"2014-0{1 + v % 9}-1{v % 10}",
                         "SEX": "F" if i % 3 else "M", "ARM": ["Placebo", "Drug A", "Drug B"][i % 3]})
    return pd.DataFrame(rows).astype(STRING)


def dp_config(df, **dp_settings):
    config, _ = default_config(df, "marginals")
    config.dp = {"epsilon": 3.0, **dp_settings}
    return config


# --- accounting ------------------------------------------------------------------------------

@pytest.mark.parametrize("eps", [0.1, 1.0, 3.0, 10.0])
@pytest.mark.parametrize("delta", [1e-9, 1e-6, 1e-3])
def test_rho_and_epsilon_round_trip(eps, delta):
    assert math.isclose(dp.epsilon_for(dp.rho_for(eps, delta), delta), eps, rel_tol=1e-9)


def test_gaussian_noise_matches_the_budget():
    rho = 0.05
    assert math.isclose(1 / (2 * dp.sigma_for(rho) ** 2), rho)


def test_a_table_never_spends_more_than_its_share():
    df = visits()
    result = make_puppet(df, dp_config(df, unit="USUBJID"), KEY)
    info = result.info["dp"]
    assert info["rho_spent"] <= info["rho"] * (1 + 1e-9)
    assert math.isclose(info["table_epsilon"], 3.0, rel_tol=1e-3)
    assert info["units"] == df["USUBJID"].nunique()


# --- person-level sensitivity ----------------------------------------------------------------

@pytest.mark.parametrize("max_rows", [1, 3, 100])
def test_each_person_weighs_at_most_one(max_rows):
    df = visits()
    rows, w = dp.unit_rows(df, "USUBJID", max_rows, np.random.default_rng(1))
    per_person = pd.Series(w).groupby(df["USUBJID"].to_numpy()[rows]).agg(["sum", "size"])
    assert np.allclose(per_person["sum"], 1.0) and per_person["size"].max() <= max_rows
    assert set(per_person.index) == set(df["USUBJID"])  # nobody dropped entirely


def test_removing_a_person_changes_any_histogram_by_at_most_one():
    df = visits(60)
    codes = pd.factorize(df["VSORRES"])[0]
    n_bins = codes.max() + 1
    rng = np.random.default_rng(0)
    rows, w = dp.unit_rows(df, "USUBJID", 100, rng)
    full = np.bincount(codes[rows], weights=w, minlength=n_bins)
    for person in df["USUBJID"].unique()[:20]:
        rest = df["USUBJID"] != person
        r2, w2 = dp.unit_rows(df[rest].reset_index(drop=True), "USUBJID", 100, rng)
        less = np.bincount(codes[rest.to_numpy()][r2], weights=w2, minlength=n_bins)
        diff = full - less
        assert np.abs(diff).sum() <= 1 + 1e-9 and np.sqrt((diff ** 2).sum()) <= 1 + 1e-9


def test_rows_without_a_unit_count_as_their_own_person():
    df = pd.DataFrame({"USUBJID": ["a", "a", None, None]})
    rows, w = dp.unit_rows(df, "USUBJID", 100, np.random.default_rng(0))
    assert list(w) == [0.5, 0.5, 1.0, 1.0]


# --- which labels come out -------------------------------------------------------------------

def test_a_label_only_one_person_has_is_never_released():
    df = visits()
    df.loc[df["USUBJID"] == "01-701-1000", "ARM"] = "Compassionate use"  # one person, several rows
    for seed in range(10):
        config = dp_config(df, unit="USUBJID", epsilon=10.0)
        config.seed = seed
        result = make_puppet(df, config, KEY)
        assert "Compassionate use" not in set(result.puppet["ARM"])
        assert {"Placebo", "Drug A", "Drug B"} <= set(result.puppet["ARM"])


def test_a_unique_row_label_is_never_released_without_a_unit():
    df = pd.DataFrame({"x": ["common"] * 400 + ["rare"]}).astype(STRING)
    config, _ = default_config(df, "marginals")
    config.dp = {"epsilon": 10.0}
    warnings_seen = []
    for seed in range(10):
        config.seed = seed
        result = make_puppet(df, config, KEY)
        assert "rare" not in set(result.puppet["x"])
        warnings_seen += result.warnings
    assert any("too rare to release" in w for w in warnings_seen)


def test_public_labels_are_used_as_given():
    df = visits()
    config = dp_config(df, unit="USUBJID")
    config.column("ARM").params["dp_labels"] = ["Placebo", "Drug A", "Drug B", "Drug C"]
    out = make_puppet(df, config, KEY).puppet
    released = set(out["ARM"].dropna())
    assert {"Placebo", "Drug A", "Drug B"} <= released <= {"Placebo", "Drug A", "Drug B", "Drug C"}


def test_no_real_ids_and_fresh_unit_ids():
    df = visits()
    config = dp_config(df, unit="USUBJID")
    out = make_puppet(df, config, KEY).puppet
    assert not set(out["USUBJID"]) & set(df["USUBJID"])
    assert out["USUBJID"].nunique() <= df["USUBJID"].nunique()


# --- settings that DP refuses or changes -----------------------------------------------------

@pytest.mark.parametrize("bad", [{"epsilon": 0}, {"epsilon": -1}, {"epsilon": 1000}, {"delta": 0.5},
                                 {"max_rows_per_unit": 0}, {"unit": "NOPE"}])
def test_bad_settings_are_refused(bad):
    df = visits(20)
    with pytest.raises(ConfigError):
        make_puppet(df, dp_config(df, **bad), KEY)


def test_joint_level_is_refused():
    df = visits(20)
    config = dp_config(df)
    config.fidelity = "joint"
    with pytest.raises(ConfigError, match="Joint"):
        make_puppet(df, config, KEY)


def test_omics_is_refused():
    config = PuppetConfig(columns=[], matrix={"engine": "omics"}, dp={"epsilon": 1.0})
    with pytest.raises(ConfigError, match="omics"):
        dp.validate(config)


def test_real_value_actions_are_synthesized_with_a_warning():
    df = visits()
    config = dp_config(df, unit="USUBJID")
    config.column("ARM").action = "keep"
    config.column("VSORRES").action = "generalize"
    result = make_puppet(df, config, KEY)
    assert any(w.startswith("ARM: keep uses real values") for w in result.warnings)
    assert any(w.startswith("VSORRES: generalize uses real values") for w in result.warnings)
    assert not any("kept verbatim" in w for w in result.warnings)
    assert not any(w.startswith("USUBJID") for w in result.warnings)
    assert config.column("ARM").action == "keep"  # the user's settings aren't changed


def test_settings_survive_save_and_load(tmp_path):
    df = visits(20)
    config = dp_config(df, unit="USUBJID", delta=1e-7)
    config.save(tmp_path / "c.json")
    assert PuppetConfig.load(tmp_path / "c.json").dp == {"epsilon": 3.0, "unit": "USUBJID", "delta": 1e-7}


# --- puppets made under DP -------------------------------------------------------------------

def test_iso_dates_stay_valid_dates():
    df = visits()
    df.loc[df.index % 5 == 0, "VSDTC"] = "2014-03"  # partial dates, as in SDTM
    out = make_puppet(df, dp_config(df, unit="USUBJID"), KEY).puppet["VSDTC"].dropna().astype(str)
    assert len(out) and out.str.fullmatch(r"\d{4}(-\d{2}(-\d{2})?)?").all()
    assert pd.to_datetime(out, format="ISO8601").notna().all()


def test_same_seed_same_puppet():
    df = visits()
    a = make_puppet(df, dp_config(df, unit="USUBJID"), KEY).puppet
    b = make_puppet(df, dp_config(df, unit="USUBJID"), KEY).puppet
    pd.testing.assert_frame_equal(a, b)


def test_report_states_the_guarantee():
    df = visits()
    config = dp_config(df, unit="USUBJID")
    puppet = make_puppet(df, config, KEY).puppet
    checks = build_report(df, puppet, config, KEY)["privacy"]["checks"]
    assert checks[0]["name"] == "Differential privacy"
    assert "ε = 3" in checks[0]["detail"] and "USUBJID" in checks[0]["detail"]


def test_bundle_joins_hold_with_no_real_ids(tmp_path):
    vs = visits(80)
    ids = vs["USUBJID"].unique()
    dm = pd.DataFrame({"USUBJID": ids, "AGE": [str(40 + i % 40) for i in range(len(ids))],
                       "SEX": ["F", "M"] * (len(ids) // 2)})
    ta = pd.DataFrame({"ARMCD": ["PBO", "DRUGA", "DRUGB"] * 4, "TAETORD": [str(i % 4 + 1) for i in range(12)]})
    for name, frame in {"DM.csv": dm, "VS.csv": vs, "TA.csv": ta}.items():
        frame.to_csv(tmp_path / name, index=False)
    ds = load_many([tmp_path / n for n in ("DM.csv", "VS.csv", "TA.csv")])
    for d in ds:
        d.config.dp = {"epsilon": 3.0}
    made = make_bundle(ds, [], None, KEY)
    dm_ids, vs_ids = set(made[0].puppet["USUBJID"]), set(made[1].puppet["USUBJID"].dropna())
    assert vs_ids <= dm_ids and not dm_ids & set(ids)
    assert made[0].info["dp"]["unit"] == "USUBJID" and made[0].info["dp"]["tables"] == 3
    assert made[2].info["dp"]["unit"] is None and made[2].info["dp"]["tables"] == 1
    # the person's share: two tables plus the ID pool, together exactly the budget
    shares = sum(m.info["dp"]["rho"] for m in made[:2]) + made[0].info["dp"]["rho"]
    assert math.isclose(shares, dp.rho_for(3.0, dp.DEFAULT_DELTA / 2))


def test_cli_turns_dp_on(tmp_path, capsys):
    from sockpuppet.cli import main

    df = visits(200)
    df.to_csv(tmp_path / "VS.csv", index=False)
    assert main(["make", str(tmp_path / "VS.csv"), "--epsilon", "5", "--unit", "USUBJID", "--no-report"]) == 0
    assert "differential privacy: epsilon=5, delta=1e-06 for each USUBJID" in capsys.readouterr().out
    out = pd.read_csv(tmp_path / "VS.puppet.csv", dtype=str)
    assert not set(out["USUBJID"]) & set(df["USUBJID"])


# --- secret noise, finding the person ---------------------------------------------------------

def test_noise_needs_the_secret_key():
    df = visits()
    a = make_puppet(df, dp_config(df, unit="USUBJID"), KEY).puppet
    b = make_puppet(df, dp_config(df, unit="USUBJID"), bytes(64)).puppet
    assert not a["VSORRES"].equals(b["VSORRES"])  # same seed, other key: other noise


def test_person_column_is_found_by_name():
    df = visits()
    config, _ = default_config(df, "marginals")
    config.dp = {"epsilon": 3.0}  # no unit given: detected
    assert make_puppet(df, config, KEY).info["dp"]["unit"] == "USUBJID"
    config.dp = {"epsilon": 3.0, "unit": None}  # explicitly one row per person
    assert make_puppet(df, config, KEY).info["dp"]["unit"] is None


def synthea_like(tmp_path, n=60):
    """The person key under three names, as in Synthea: patients.Id, encounters.PATIENT,
    claims.PATIENTID; and an encounter key (encounters.Id = claims.APPOINTMENTID)."""
    rng = np.random.default_rng(0)
    pid = [f"{i:08x}-4b1e-9c2d-{i * 7919:012x}" for i in range(n)]
    pd.DataFrame({"Id": pid, "GENDER": rng.choice(["F", "M"], n),
                  "BIRTHDATE": [f"19{40 + i % 50}-0{1 + i % 9}-1{i % 10}" for i in range(n)]}).to_csv(tmp_path / "patients.csv", index=False)
    enc = pd.DataFrame({"Id": [f"e{j:06d}-{j * 31:05d}" for j in range(n * 5)], "PATIENT": [pid[j % n] for j in range(n * 5)],
                        "CODE": rng.choice(["185349003", "162673000", "410620009"], n * 5)})
    enc.to_csv(tmp_path / "encounters.csv", index=False)
    pd.DataFrame({"Id": [f"c{j:07d}" for j in range(n * 5)], "PATIENTID": enc["PATIENT"], "APPOINTMENTID": enc["Id"],
                  "DEPARTMENTID": [str(1 + j % 12) for j in range(n * 5)],
                  "AMOUNT": np.round(rng.lognormal(4, 1, n * 5), 2)}).to_csv(tmp_path / "claims.csv", index=False)
    pd.DataFrame({"CHARGEID": [str(j) for j in range(n * 20)],
                  "TYPE": rng.choice(["CHARGE", "PAYMENT"], n * 20)}).to_csv(tmp_path / "ledger.csv", index=False)
    return load_many([tmp_path / f for f in ("patients.csv", "encounters.csv", "claims.csv", "ledger.csv")])


def test_keys_with_other_names_are_linked_by_value(tmp_path):
    from sockpuppet.datasets import key_columns, person_key, shared_ids

    ds = synthea_like(tmp_path)
    keys = shared_ids(ds)
    person = person_key(keys)
    assert key_columns(person) == {0: "Id", 1: "PATIENT", 2: "PATIENTID"}
    assert any(key_columns(k) == {1: "Id", 2: "APPOINTMENTID"} for k in keys)
    assert not any(3 in k["tables"] for k in keys)  # codes 1-12 among a counter aren't a key


def test_joins_hold_across_names_without_dp(tmp_path):
    ds = synthea_like(tmp_path)
    made = make_bundle(ds, [], None, KEY)
    patients, encounters, claims = (set(m.puppet[c].dropna()) for m, c in
                                    zip(made, ("Id", "PATIENT", "PATIENTID")))
    assert encounters <= patients and claims <= patients
    assert not patients & set(ds[0].df["Id"])


def test_dp_bundle_protects_people_across_names(tmp_path):
    ds = synthea_like(tmp_path)
    for d in ds:
        d.config.dp = {"epsilon": 3.0}
    made = make_bundle(ds, [], None, KEY)
    units = [m.info["dp"]["unit"] for m in made]
    assert units == ["Id", "PATIENT", "PATIENTID", None]
    assert [m.info["dp"]["tables"] for m in made] == [4, 4, 4, 1]
    assert set(made[1].puppet["PATIENT"]) <= set(made[0].puppet["Id"])


def test_a_table_without_the_person_column_is_linked_through_another_key(tmp_path):
    rng = np.random.default_rng(1)
    subjects = [str(10000032 + 17 * i) for i in range(80)]
    adm = pd.DataFrame({"subject_id": [subjects[i % 80] for i in range(200)],
                        "hadm_id": [str(20000000 + 131 * i) for i in range(200)],
                        "admission_type": rng.choice(["EW EMER.", "URGENT", "ELECTIVE"], 200)})
    labs = pd.DataFrame({"hadm_id": rng.choice(adm["hadm_id"], 3000), "valuenum": np.round(rng.normal(5, 1, 3000), 1)})
    adm.to_csv(tmp_path / "admissions.csv", index=False)
    labs.to_csv(tmp_path / "labevents.csv", index=False)
    ds = load_many([tmp_path / "admissions.csv", tmp_path / "labevents.csv"])
    for d in ds:
        d.config.dp = {"epsilon": 3.0}
    made = make_bundle(ds, [], None, KEY)
    lab = made[1].info["dp"]
    assert lab["unit_label"] == "subject_id (through hadm_id)" and lab["tables"] == 3
    assert lab["units"] <= 80  # people, not rows or admissions
    report = made[1].report["privacy"]["checks"][0]["detail"]
    assert "subject_id (through hadm_id)" in report


def test_id_like_column_names_are_flagged():
    df = pd.DataFrame({f"P{i:03d}": np.round(np.random.default_rng(i).normal(0, 1, 50), 2).astype(str)
                       for i in range(1, 9)}).astype(STRING)
    config, _ = default_config(df, "marginals")
    config.dp = {"epsilon": 3.0}
    warnings = make_puppet(df, config, KEY).warnings
    assert any("column names look like IDs (P001, P002, P003" in w for w in warnings)


def test_bundle_readme_states_the_guarantee(tmp_path):
    import zipfile

    from sockpuppet.datasets import save_bundle

    ds = synthea_like(tmp_path)
    for d in ds:
        d.config.dp = {"epsilon": 2.0}
    path = save_bundle(make_bundle(ds, [], None, KEY), tmp_path / "b.zip")
    readme = zipfile.ZipFile(path).read("README.txt").decode()
    assert "Differential privacy: epsilon = 2, delta = 1e-06 for each person (PATIENT)" in readme


def test_row_counters_and_dictionaries_are_not_people(tmp_path):
    from sockpuppet.datasets import key_columns, shared_ids

    rng = np.random.default_rng(2)
    items = pd.DataFrame({"itemid": [str(50800 + 3 * i) for i in range(400)], "label": [f"test {i}" for i in range(400)]})
    labs = pd.DataFrame({"labevent_id": [str(i) for i in range(1, 60001)],  # counts past every item code
                         "subject_id": [str(10000032 + 17 * (i % 90)) for i in range(60000)],
                         "itemid": rng.choice(items["itemid"], 60000)})
    items.to_csv(tmp_path / "d_labitems.csv", index=False)
    labs.to_csv(tmp_path / "labevents.csv", index=False)
    ds = load_many([tmp_path / "d_labitems.csv", tmp_path / "labevents.csv"])
    keys = shared_ids(ds)
    assert [key_columns(k) for k in keys] == [{0: "itemid", 1: "itemid"}]
    for d in ds:
        d.config.dp = {"epsilon": 3.0}
    made = make_bundle(ds, [], None, KEY)
    assert made[0].info["dp"]["unit_label"] is None and made[0].info["dp"]["tables"] == 1  # a dictionary: per row
    assert made[1].info["dp"]["unit"] == "subject_id"
