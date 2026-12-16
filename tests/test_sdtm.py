"""Files from clinical-data deliveries: encodings (Windows-1252, UTF-16, byte-order
marks), semicolon-separated CSV and SAS transport files."""
from pathlib import Path

import pandas as pd

from sockpuppet.datasets import load

FIXTURES = Path(__file__).parent / "fixtures"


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
