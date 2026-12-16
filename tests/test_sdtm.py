"""Sets of related clinical tables (CDISC SDTM domains): shared subject IDs, files that
can't be read, encodings, SAS transport files."""
import io
import zipfile
from pathlib import Path

import pandas as pd

from sockpuppet.datasets import load, load_many, make_bundle, shared_ids
from sockpuppet.infer import has_id_hint

FIXTURES = Path(__file__).parent / "fixtures"
KEY = bytes(range(64))


def domains(tmp: Path) -> dict[str, Path]:
    ids = [f"01-701-{1000 + i}" for i in range(40)]
    dm = pd.DataFrame({"STUDYID": "PILOT", "USUBJID": ids, "SUBJID": [str(1000 + i) for i in range(40)],
                       "SITEID": [str(701 + i % 4) for i in range(40)], "AGE": [str(50 + i % 30) for i in range(40)],
                       "ARM": ["Placebo", "Drug"] * 20})
    ae = pd.DataFrame({"USUBJID": [ids[i % 30] for i in range(90)], "AESEQ": [str(i % 3 + 1) for i in range(90)],
                       "AEDECOD": ["HEADACHE", "NAUSEA", "RASH"] * 30})
    paths = {"DM.csv": tmp / "DM.csv", "AE.csv": tmp / "AE.csv"}
    dm.to_csv(paths["DM.csv"], index=False)
    ae.to_csv(paths["AE.csv"], index=False)
    return paths


def test_sdtm_style_names_are_ids_or_codes():
    assert has_id_hint("SUBJID") and has_id_hint("SITEID") and has_id_hint("USUBJID")
    assert not has_id_hint("COVID") and not has_id_hint("LIPID") and not has_id_hint("grid")


def test_shared_subject_ids_join_across_puppets(tmp_path):
    paths = domains(tmp_path)
    ds = load_many(list(paths.values()), list(paths))
    dm = ds[0].config
    assert dm.column("SUBJID").type == "id" and dm.column("SITEID").type == "categorical"
    keys = shared_ids(ds)
    assert [k["column"] for k in keys] == ["USUBJID"] and keys[0]["tables"] == [0, 1]
    ds[1].config.column("USUBJID").action = "keep"  # even if someone changes it, joins and privacy hold
    made = make_bundle(ds, [], None, KEY)
    dm_ids, ae_ids = set(made[0].puppet["USUBJID"]), set(made[1].puppet["USUBJID"].dropna())
    assert ae_ids <= dm_ids
    assert not dm_ids & set(pd.read_csv(paths["DM.csv"], dtype=str)["USUBJID"])


def test_unreadable_files_are_left_out_with_a_reason(tmp_path):
    paths = domains(tmp_path)
    (tmp_path / "SE.csv").write_text("STUDYID,USUBJID,SESEQ\n")
    (tmp_path / "define.xml").write_text("<?xml version='1.0'?><ODM/>")
    skipped = []
    ds = load_many([paths["DM.csv"], tmp_path / "SE.csv", tmp_path / "define.xml"], skipped=skipped)
    assert [d.name for d in ds] == ["DM.csv"]
    assert dict(skipped) == {"SE.csv": "it has column names but no rows", "define.xml": "it isn't a data table (.xml)"}
    assert not any(str(tmp_path) in why for _, why in skipped)


def test_latin1_and_bom_files(tmp_path):
    (tmp_path / "co.csv").write_bytes("USUBJID,COVAL\n01-701-1015,Patient très fatigué\n".encode("cp1252"))
    (tmp_path / "bom.csv").write_bytes(b"\xef\xbb\xbfSTUDYID,DOMAIN\nX,DM\n")
    assert load(tmp_path / "co.csv").df["COVAL"].iloc[0] == "Patient très fatigué"
    assert list(load(tmp_path / "bom.csv").df.columns) == ["STUDYID", "DOMAIN"]


def test_sas_transport_file():
    ds = load(FIXTURES / "cdiscpilot01_ex.xpt")
    assert ds.kind == "table" and ds.rows == 591 and "USUBJID" in ds.df.columns
    assert ds.df["EXSEQ"].iloc[0] == "1"  # SAS numbers that are whole stay integers
    assert ds.source_format == "csv"  # read only: puppets are written as CSV


def test_zip_of_tables_unpacks(tmp_path):
    paths = domains(tmp_path)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, p in paths.items():
            z.write(p, name)
        z.writestr("define.xml", "<ODM/>")
    (tmp_path / "sdtm.zip").write_bytes(buf.getvalue())
    skipped = []
    ds = load_many([tmp_path / "sdtm.zip"], skipped=skipped)
    assert sorted(d.name for d in ds) == ["AE.csv", "DM.csv"] and [n for n, _ in skipped] == ["define.xml"]


def test_degree_sign_in_windows_1252_anywhere(tmp_path):
    """The tester's error: 'utf-8' codec can't decode byte 0xb0 (a ° in °C), deep in the file and in the header."""
    rows = "".join(f"01-701-{1000 + i},TEMP,{36 + i % 3}.{i % 10},°C\n" for i in range(3000))
    (tmp_path / "VS.csv").write_bytes(("USUBJID,VSTESTCD,VSORRES,VSORRESU\n" + rows).encode("cp1252"))
    (tmp_path / "VSµ.csv").write_bytes(("USUBJID,TEMP_°C\n" + "01-701-1015,36.6\n" * 20).encode("cp1252"))
    skipped = []
    ds = load_many([tmp_path / "VS.csv", tmp_path / "VSµ.csv"], skipped=skipped)
    assert not skipped
    assert ds[0].df["VSORRESU"].iloc[-1] == "°C" and "TEMP_°C" in ds[1].df.columns


def test_partial_iso_dates_keep_their_precision(tmp_path):
    """SDTM --DTC columns mix "2003", "2003-05", "2003-05-14" and "2003-05-14T09:30".
    The puppet must hold valid dates with about the same mix, not merged categories."""
    import re
    from collections import Counter
    from sockpuppet.datasets import make, save
    real = ["2003"] * 120 + ["2003-05"] * 80 + [f"2003-05-{d:02d}" for d in range(1, 29)] * 5 + \
           [f"2004-01-{d:02d}T09:{d:02d}" for d in range(1, 29)] * 2 + [None] * 20
    pd.DataFrame({"CMTRT": "ASPIRIN", "CMSTDTC": real}).to_csv(tmp_path / "CM.csv", index=False)
    ds = load(tmp_path / "CM.csv")
    spec = ds.config.column("CMSTDTC")
    assert spec.type == "date" and spec.params["date_format"] == "ISO8601"
    out = save(make(ds, ds.config, KEY), tmp_path / "out.csv", "csv")
    puppet = pd.read_csv(out, dtype=str)["CMSTDTC"].dropna()
    assert puppet.str.match(r"^\d{4}(-\d{2}(-\d{2}(T\d{2}:\d{2})?)?)?$").all()
    shapes = Counter(re.sub(r"\d", "9", v) for v in puppet)
    assert shapes["9999"] > 60 and shapes["9999-99"] > 40 and shapes["9999-99-99"] > 70 and shapes["9999-99-99T99:99"] > 20


def test_column_that_is_an_id_in_one_table_only_is_not_a_key(tmp_path):
    """VISIT is unique in the visit list (TV) but a repeated label everywhere else."""
    visits = ["SCREENING", "BASELINE", "WEEK 2", "WEEK 4", "WEEK 8", "WEEK 12"] * 2
    tv = pd.DataFrame({"VISITNUM": [str(i) for i in range(12)], "VISIT": [f"{v} {i}" for i, v in enumerate(visits)]})
    vs = pd.DataFrame({"USUBJID": [f"S{i % 20}" for i in range(240)], "VISIT": [f"{visits[i % 12]} {i % 12}" for i in range(240)]})
    lb = vs.rename(columns={})
    for name, df in {"TV": tv, "VS": vs, "LB": lb}.items():
        df.to_csv(tmp_path / f"{name}.csv", index=False)
    ds = load_many([tmp_path / f"{n}.csv" for n in ("TV", "VS", "LB")])
    assert ds[0].config.column("VISIT").type == "id"
    assert "VISIT" not in [k["column"] for k in shared_ids(ds)]


def test_utf16_and_semicolon_files(tmp_path):
    """Excel's "Unicode Text" export is UTF-16; European Excel writes ";"-separated .csv
    with decimal commas, which fooled the delimiter sniffer."""
    df = pd.DataFrame({"name": ["a", "b", "c"] * 10, "temp": ["37.5 °C"] * 30})
    (tmp_path / "u16.txt").write_bytes(df.to_csv(sep="\t", index=False).encode("utf-16"))
    assert load(tmp_path / "u16.txt").df.shape == (30, 2)
    (tmp_path / "eu.csv").write_bytes("Gewicht;Größe\n70,5;1,80\n80,2;1,75\n81,0;1,70\n".encode("cp1252"))
    assert list(load(tmp_path / "eu.csv").df.columns) == ["Gewicht", "Größe"]
    (tmp_path / "plain.csv").write_text('id,note\n1,"a; b; c"\n2,"d; e"\n3,x\n')
    assert list(load(tmp_path / "plain.csv").df.columns) == ["id", "note"]


def test_partial_dates_with_keep_generalize_tz_and_binary_outputs(tmp_path):
    from sockpuppet.datasets import make, save
    real = ["2003", "2003-05", "2003-05-14", "2003-05-14T09:30:15.123", "2003-05-14T09:30+01:00"] * 12
    pd.DataFrame({"D": real}).to_csv(tmp_path / "d.csv", index=False)
    ds = load(tmp_path / "d.csv")
    spec = ds.config.column("D")
    assert spec.type == "date" and spec.params["date_format"] == "ISO8601"
    assert set(spec.params["iso_precision"]) == {"4", "7", "10", "16", "19"}
    spec.action = "keep"  # values as written, not "2003" turned into a full date
    kept = pd.read_csv(save(make(ds, ds.config, KEY), tmp_path / "k.csv", "csv"), dtype=str)["D"]
    assert set(kept) <= set(real)
    spec.action, spec.params["granularity"] = "generalize", "month"
    coarse = pd.read_csv(save(make(ds, ds.config, KEY), tmp_path / "g.csv", "csv"), dtype=str)["D"]
    assert set(coarse) == {"2003", "2003-05"}
    spec.action = "synthesize"
    for fmt in ("parquet", "xlsx"):
        out = save(make(ds, ds.config, KEY), tmp_path / f"s.{fmt}", fmt)
        back = pd.read_parquet(out)["D"] if fmt == "parquet" else pd.read_excel(out, dtype=str)["D"]
        assert back.dropna().astype(str).str.match(r"^\d{4}(-\d{2}(-\d{2}(T\d{2}:\d{2}(:\d{2})?)?)?)?$").all(), fmt


def test_ids_written_as_floats_still_join(tmp_path):
    """pandas writes integer IDs with gaps as "1001.0"; DM's "1001" is the same subject."""
    (tmp_path / "A.csv").write_text("PID,AGE\n" + "".join(f"{1000 + i},{30 + i % 40}\n" for i in range(60)))
    (tmp_path / "B.csv").write_text("PID,VAL\n" + "".join(f"{1000 + i % 50}.0,{i}\n" for i in range(120)))
    ds = load_many([tmp_path / "A.csv", tmp_path / "B.csv"])
    keys = shared_ids(ds)
    assert [k["column"] for k in keys] == ["PID"]
    a, b = (set(m.puppet["PID"].astype(str)) for m in make_bundle(ds, [], None, KEY, keys))
    assert b <= a


def test_two_table_label_column_is_not_a_key(tmp_path):
    (tmp_path / "TV.csv").write_text("VISITNUM,VISIT\n" + "".join(f"{i},VISIT {i}\n" for i in range(12)))
    (tmp_path / "SV.csv").write_text("USUBJID,VISIT\n" + "".join(f"S{i % 30},VISIT {i % 12}\n" for i in range(300)))
    assert shared_ids(load_many([tmp_path / "TV.csv", tmp_path / "SV.csv"])) == []


def test_unpacked_archives_are_removed(tmp_path):
    import glob
    import tempfile
    z = tmp_path / "set.zip"
    with zipfile.ZipFile(z, "w") as zz:
        zz.writestr("DM.csv", "USUBJID,AGE\n" + "".join(f"S{i},{40 + i % 30}\n" for i in range(50)))
        zz.writestr("__MACOSX/._DM.csv", b"\x00\x05\x16\x07")
    before = set(glob.glob(tempfile.gettempdir() + "/sockpuppet-bundle-*"))
    skipped = []
    assert [d.name for d in load_many([z], ["set.zip"], skipped)] == ["DM.csv"] and skipped == []
    assert set(glob.glob(tempfile.gettempdir() + "/sockpuppet-bundle-*")) == before


def test_small_table_converted_to_omics_starts_at_shape(tmp_path):
    from sockpuppet.datasets import as_omics
    rng = __import__("numpy").random.default_rng(0)
    df = pd.DataFrame({"gene": [f"G{i}" for i in range(200)], **{f"s{j}": rng.poisson(20, 200) for j in range(8)}})
    df.to_csv(tmp_path / "m.csv", index=False)
    assert as_omics(load(tmp_path / "m.csv"), "rows").config.fidelity == "shape"


def test_partial_dates_in_chunked_columns():
    """Big files arrive as several Arrow chunks; the phase-3 run failed on them."""
    import pyarrow as pa
    from sockpuppet.infer import iso_lengths, to_datetime
    s = pd.Series(pd.arrays.ArrowStringArray(pa.chunked_array([["2003", "2003-05"], ["2003-05-14T09:30+01:00", None]])))
    assert iso_lengths(s).tolist() == [4, 7, 16, 0]
    assert to_datetime(s, "ISO8601").notna().tolist() == [True, True, True, False]
