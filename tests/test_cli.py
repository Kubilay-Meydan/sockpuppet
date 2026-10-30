import json
import os

import pandas as pd
import pytest

from sockpuppet.cli import main
from sockpuppet.io import read_table


@pytest.mark.parametrize("ext", [".csv", ".tsv", ".xlsx", ".parquet"])
def test_make_roundtrip_formats(tmp_path, patients, isolated_home, ext):
    src = tmp_path / f"patients{ext}"
    if ext == ".csv":
        patients.to_csv(src, index=False)
    elif ext == ".tsv":
        patients.to_csv(src, sep="\t", index=False)
    elif ext == ".xlsx":
        patients.to_excel(src, index=False)
    else:
        patients.to_parquet(src, index=False)

    assert read_table(src).shape == patients.shape
    assert main(["make", str(src)]) == 0
    out = tmp_path / f"patients.puppet{ext}"
    puppet = read_table(out)
    assert list(puppet.columns) == list(patients.columns)
    assert len(puppet) == len(patients)

    runs = list((isolated_home / "runs").iterdir())
    assert len(runs) == 1
    mapping = json.loads((runs[0] / "mapping.json").read_text())
    assert mapping["pseudonymized"]["patient_id"]["column"] == "patient_id"
    assert oct(os.stat(runs[0] / "mapping.json").st_mode)[-3:] == "600"


def test_csv_puppet_keeps_text_formats(tmp_path, patients):
    src = tmp_path / "p.csv"
    patients.to_csv(src, index=False)
    main(["make", str(src)])
    puppet = pd.read_csv(tmp_path / "p.puppet.csv", dtype=str)
    assert puppet["visit_date"].str.fullmatch(r"\d\d\.\d\d\.\d{4}").all()
    assert puppet["bmi"].dropna().str.fullmatch(r"\d+\.\d").all()
    assert puppet["patient_id"].str.fullmatch(r"[A-Z]{2}-\d{5}").all()


def test_init_then_make_with_edited_config(tmp_path, patients):
    src = tmp_path / "p.csv"
    patients.to_csv(src, index=False)
    cfg = tmp_path / "cfg.json"
    assert main(["init", str(src), "-o", str(cfg)]) == 0
    data = json.loads(cfg.read_text())
    for c in data["columns"]:
        if c["name"] == "sex":
            c["rename_to"] = "gender"
    cfg.write_text(json.dumps(data))
    assert main(["make", str(src), "-c", str(cfg), "-o", str(tmp_path / "out.csv"),
                 "--fidelity", "shape", "--rows", "50"]) == 0
    puppet = pd.read_csv(tmp_path / "out.csv")
    assert "gender" in puppet and "sex" not in puppet
    assert len(puppet) == 50


def test_ids_consistent_across_tables(tmp_path, patients):
    """Two tables sharing patient IDs get the same fakes, so they can still be joined."""
    meta = tmp_path / "meta.csv"
    patients.to_csv(meta, index=False)
    visits = tmp_path / "visits.csv"
    pd.DataFrame({"patient_id": patients["patient_id"][:120].tolist() * 2,
                  "weight": range(240)}).to_csv(visits, index=False)
    main(["make", str(meta)])
    main(["make", str(visits)])
    meta_ids = set(pd.read_csv(tmp_path / "meta.puppet.csv")["patient_id"])
    visit_ids = set(pd.read_csv(tmp_path / "visits.puppet.csv")["patient_id"])
    assert len(visit_ids) == 120 and visit_ids <= meta_ids


def test_reveal(tmp_path, patients, capsys):
    src = tmp_path / "p.csv"
    patients.to_csv(src, index=False)
    main(["make", str(src)])
    fake = pd.read_csv(tmp_path / "p.puppet.csv")["patient_id"].iloc[0]
    capsys.readouterr()
    assert main(["reveal", fake]) == 0
    assert capsys.readouterr().out.strip() in set(patients["patient_id"])


def test_inspect(tmp_path, patients, capsys):
    src = tmp_path / "p.csv"
    patients.to_csv(src, index=False)
    assert main(["inspect", str(src)]) == 0
    out = capsys.readouterr().out
    assert "patient_id" in out and "pseudonymize" in out


def test_bad_config_is_a_clean_error(tmp_path, patients, capsys):
    src = tmp_path / "p.csv"
    patients.to_csv(src, index=False)
    cfg = tmp_path / "cfg.json"
    main(["init", str(src), "-o", str(cfg)])
    data = json.loads(cfg.read_text())
    data["columns"][0]["action"] = "explode"
    cfg.write_text(json.dumps(data))
    assert main(["make", str(src), "-c", str(cfg)]) == 1
    assert "unknown action" in capsys.readouterr().err


def test_make_writes_private_report(tmp_path, patients, isolated_home, capsys):
    src = tmp_path / "p.csv"
    patients.to_csv(src, index=False)
    assert main(["make", str(src), "--fidelity", "joint"]) == 0
    out = capsys.readouterr().out
    assert "Privacy:" in out and "Fidelity:" in out
    run = next((isolated_home / "runs").iterdir())
    html = (run / "report.html").read_text()
    assert "Puppet report" in html and "<svg" in html
    assert oct(os.stat(run / "report.html").st_mode)[-3:] == "600"
    assert not (tmp_path / "report.html").exists()  # never next to the puppet


def test_headerless_unknown_extension_with_question_marks(tmp_path):
    """UCI-style file: no header row, '.data' extension, '?' for missing."""
    rows = [f"{1000 + i},{i % 10},{'?' if i % 7 == 0 else i % 5},{i % 2}" for i in range(60)]
    src = tmp_path / "sample.data"
    src.write_text("\n".join(rows) + "\n")
    df = read_table(src)
    assert list(df.columns) == ["column_1", "column_2", "column_3", "column_4"]
    assert len(df) == 60 and df["column_3"].isna().sum() == 9
    assert main(["make", str(src), "-o", str(tmp_path / "out.csv"), "--no-report"]) == 0


def test_missing_value_codes(tmp_path, patients):
    src = tmp_path / "p.csv"
    patients.assign(n_relapses=["0"] * 100 + list(patients["n_relapses"][100:])).to_csv(src, index=False)
    cfg = tmp_path / "cfg.json"
    main(["init", str(src), "-o", str(cfg)])
    data = json.loads(cfg.read_text())
    for c in data["columns"]:
        if c["name"] == "n_relapses":
            c["params"]["missing_values"] = [0]
    cfg.write_text(json.dumps(data))
    assert main(["make", str(src), "-c", str(cfg), "-o", str(tmp_path / "out.csv"), "--no-report"]) == 0
    out = pd.read_csv(tmp_path / "out.csv")
    # ~50% coded missing in the source; the puppet uses the same code, not blanks.
    assert out["n_relapses"].notna().all()
    assert 0.4 < (out["n_relapses"] == 0).mean() < 0.65


def test_duplicate_and_blank_header_names(tmp_path):
    src = tmp_path / "dup.csv"
    src.write_text("id,value,value,\n" + "\n".join(f"S{i},{i},{i * 2},{i % 3}" for i in range(30)) + "\n")
    df = read_table(src)
    assert list(df.columns) == ["id", "value", "value.2", "column_4"]
