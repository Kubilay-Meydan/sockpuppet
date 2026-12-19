import http.client
import io
import json
import threading
from http.server import ThreadingHTTPServer

import numpy as np
import pandas as pd
import pytest

from sockpuppet.schema import SchemaError, generate_from_schema
from sockpuppet.ui.server import App, make_handler


@pytest.fixture
def server():
    app = App()
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), None)
    port = httpd.server_address[1]
    httpd.RequestHandlerClass = make_handler(app, port)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield app, port
    httpd.shutdown()
    httpd.server_close()
    app.close()


def request(port, method, path, body=None, headers=None, host=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    h = {"Host": host or f"127.0.0.1:{port}", **(headers or {})}
    conn.request(method, path, body=body, headers=h)
    res = conn.getresponse()
    data = res.read()
    conn.close()
    return res.status, data, res


def post_json(port, app, path, obj):
    status, data, _ = request(port, "POST", path, json.dumps(obj).encode(),
                              {"X-SP-Token": app.token, "Content-Type": "application/json"})
    return status, json.loads(data)


def test_page_has_token_and_strict_csp(server):
    app, port = server
    status, page, res = request(port, "GET", "/")
    assert status == 200 and app.token.encode() in page
    assert "default-src 'self'" in res.getheader("Content-Security-Policy")
    status, svg, _ = request(port, "GET", "/socki/speaking.svg")
    assert status == 200 and b"<svg" in svg


def test_rejects_foreign_host_and_missing_token(server):
    app, port = server
    assert request(port, "GET", "/", host="evil.example:80")[0] == 403  # DNS rebinding
    assert request(port, "POST", "/api/upload?name=a.csv", b"a,b\n1,2\n")[0] == 403  # no token
    assert request(port, "GET", "/files/x/puppet?t=wrong")[0] == 403


def test_upload_generate_download(server, patients):
    app, port = server
    csv = patients.to_csv(index=False).encode()
    status, data, _ = request(port, "POST", "/api/upload?name=patients.csv", csv, {"X-SP-Token": app.token})
    info = json.loads(data)
    assert status == 200 and info["rows"] == len(patients) and info["cols"] == patients.shape[1]
    assert len(info["preview"]["rows"]) == 50 and len(info["stats"]) == patients.shape[1]
    config = info["config"]
    for c in config["columns"]:
        if c["name"] == "sex":
            c["rename_to"] = "gender"
    status, result = post_json(port, app, "/api/generate", {"session": info["session"], "config": config, "format": "csv"})
    assert status == 200, result
    assert result["privacy"]["label"] in ("low risk", "review", "high risk")
    assert "gender" in result["preview"]["columns"]
    status, body, res = request(port, "GET", result["download"])
    assert status == 200 and b"gender" in body.splitlines()[0]
    assert "patients.puppet.csv" in res.getheader("Content-Disposition")
    status, report, _ = request(port, "GET", result["report"])
    assert status == 200 and b"Puppet report" in report


def test_generate_with_differential_privacy(server, patients):
    app, port = server
    status, data, _ = request(port, "POST", "/api/upload?name=p.csv", patients.to_csv(index=False).encode(),
                              {"X-SP-Token": app.token})
    info = json.loads(data)
    assert info["config"]["dp"] is None
    config = {**info["config"], "dp": {"epsilon": 3, "unit": "patient_id"}}
    status, result = post_json(port, app, "/api/generate", {"session": info["session"], "config": config, "format": "csv"})
    assert status == 200, result
    assert result["privacy"]["checks"][0]["name"] == "Differential privacy"
    config = {**config, "fidelity": "joint"}
    status, result = post_json(port, app, "/api/generate", {"session": info["session"], "config": config, "format": "csv"})
    assert status == 400 and "Joint" in result["error"]


def test_bad_config_is_a_400(server, patients):
    app, port = server
    status, data, _ = request(port, "POST", "/api/upload?name=p.csv", patients.to_csv(index=False).encode(),
                              {"X-SP-Token": app.token})
    info = json.loads(data)
    info["config"]["columns"][0]["action"] = "explode"
    status, result = post_json(port, app, "/api/generate", {"session": info["session"], "config": info["config"]})
    assert status == 400 and "unknown action" in result["error"]


def test_unreadable_upload_is_a_400(server):
    app, port = server
    status, data, _ = request(port, "POST", "/api/upload?name=x.xlsx", b"not a spreadsheet", {"X-SP-Token": app.token})
    assert status == 400 and "couldn't read" in json.loads(data)["error"]


def test_create_table(server):
    app, port = server
    status, info = post_json(port, app, "/api/create", {"name": "patients", "rows": 120, "format": "csv", "columns": [
        {"name": "patient_id", "type": "id", "spec": "PT-00000"},
        {"name": "age", "type": "integer", "spec": "18-90", "missing": 0.1},
        {"name": "visit", "type": "date", "spec": "01.01.2020..31.12.2024"},
    ]})
    assert status == 200 and info["rows"] == 120
    status, body, _ = request(port, "GET", info["download"])
    df = pd.read_csv(pd.io.common.BytesIO(body), dtype=str)
    assert df["patient_id"].str.fullmatch(r"PT-\d{5}").all() and df["patient_id"].is_unique
    assert df["patient_id"].str[3:].nunique() > 100  # digits vary (an all-zero pattern used to stay 00000)
    assert df["visit"].str.fullmatch(r"\d\d\.\d\d\.\d{4}").all()


def test_schema_generator():
    df = generate_from_schema([
        {"name": "age", "type": "integer", "spec": "18-90"},
        {"name": "bmi", "type": "continuous", "spec": "16.0-42.5"},
        {"name": "dx", "type": "categorical", "spec": "a, b, c", "missing": 0.5},
        {"name": "notes", "type": "text", "spec": "2-5"},
    ], 400, seed=1)
    age = df["age"].astype(int)
    assert age.between(18, 90).all() and df["bmi"].str.fullmatch(r"\d+\.\d").all()
    assert set(df["dx"].dropna()) <= {"a", "b", "c"} and 0.4 < df["dx"].isna().mean() < 0.6
    with pytest.raises(SchemaError):
        generate_from_schema([{"name": "x", "type": "integer", "spec": "lots"}], 10)
    with pytest.raises(SchemaError):
        generate_from_schema([{"name": "x"}, {"name": "x"}], 10)
    with pytest.raises(SchemaError):  # only 10 possible IDs
        generate_from_schema([{"name": "id", "type": "id", "spec": "A-0"}], 50)


def test_meta_and_quit(server):
    app, port = server
    status, data, _ = request(port, "GET", "/api/meta")
    meta = json.loads(data)
    assert status == 200 and meta["home"] and meta["version"]
    assert request(port, "POST", "/api/quit", b"{}")[0] == 403  # needs the token
    status, result = post_json(port, app, "/api/quit", {})
    assert status == 200 and result["ok"]


def omics_files(n=8, k=60, seed=0):
    rng = np.random.default_rng(seed)
    names = [f"MCL1-{c}_BC2CT_L00{i}" for i, c in enumerate("ABCDEFGH"[:n])]
    x = rng.negative_binomial(5, 0.05, size=(k, n))
    counts = pd.DataFrame(np.c_[np.arange(k), x], columns=["gene"] + names).to_csv(sep="\t", index=False).encode()
    meta = pd.DataFrame({"description": [f"Sample name: MCL1-{c}" for c in "ABCDEFGH"[:n]],
                         "cell": ["basal"] * (n // 2) + ["luminal"] * (n - n // 2)}).to_csv(index=False).encode()
    return counts, meta


def upload(port, app, name, body, bundle=None):
    q = f"/api/upload?name={name}" + (f"&bundle={bundle}" if bundle else "")
    status, data, _ = request(port, "POST", q, body, {"X-SP-Token": app.token})
    return status, json.loads(data)


def test_omics_upload_describe_generate(server):
    app, port = server
    counts, _ = omics_files()
    status, info = upload(port, app, "counts.tsv", counts)
    assert status == 200 and info["mode"] == "omics" and info["rows"] == 8 and info["cols"] == 60
    assert len(info["samples"]) == 8 and info["featurePreview"]["annotationCols"] == 1
    assert "negative_binomial" in info["models"] and info["config"]["fidelity"] == "shape"
    cfg = info["config"]
    cfg["matrix"]["groups"] = {s["name"]: ("a" if i < 4 else "b") for i, s in enumerate(info["samples"])}
    cfg["matrix"]["samples_out"] = 12
    fmt = info["outputs"][0][0]
    status, result = post_json(port, app, "/api/generate", {"session": info["session"], "index": 0, "config": cfg, "format": fmt})
    assert status == 200, result
    assert result["rows"] == 12 and result["privacy"]["checks"]
    status, body, _ = request(port, "GET", result["download"])
    assert status == 200 and body
    status, report, _ = request(port, "GET", result["report"])
    assert status == 200


def test_convert_table_to_omics_and_back(server):
    app, port = server
    counts, _ = omics_files()
    _, info = upload(port, app, "counts.tsv", counts)
    status, table = post_json(port, app, "/api/convert", {"session": info["session"], "index": 0, "to": "table"})
    assert status == 200 and table["mode"] == "table" and table["cols"] == 9
    status, back = post_json(port, app, "/api/convert", {"session": info["session"], "index": 0, "to": "omics", "axis": "rows"})
    assert status == 200 and back["mode"] == "omics" and back["rows"] == 8


def test_bundle_upload_link_generate_remove(server):
    app, port = server
    counts, meta = omics_files()
    status, first = upload(port, app, "counts.tsv", counts, bundle="new")
    assert status == 200
    sid = first["session"]
    upload(port, app, "meta.csv", meta, bundle=sid)
    status, info = post_json(port, app, "/api/bundle/open", {"session": sid})
    assert status == 200 and info["mode"] == "bundle" and len(info["datasets"]) == 2
    link = info["links"][0]
    assert link["matched"] == 8 and "cell" in link["groupCandidates"]
    configs = {str(d["index"]): d["config"] for d in info["datasets"]}
    status, made = post_json(port, app, "/api/bundle/generate", {"session": sid, "configs": configs, "formats": {}, "groupColumn": "cell"})
    assert status == 200, made
    assert len(made["results"]) == 2
    status, body, res = request(port, "GET", made["download"])
    assert status == 200 and body[:2] == b"PK"
    status, rest = post_json(port, app, "/api/remove", {"session": sid, "index": 1})
    assert status == 200 and rest["mode"] in ("omics", "bundle")


def test_adding_files_to_an_open_table_makes_a_bundle(server):
    app, port = server
    counts, meta = omics_files()
    _, info = upload(port, app, "counts.tsv", counts)
    upload(port, app, "meta.csv", meta, bundle=info["session"])
    status, both = post_json(port, app, "/api/bundle/open", {"session": info["session"]})
    assert status == 200 and both["mode"] == "bundle"
    assert sorted(d["name"] for d in both["datasets"]) == ["counts.tsv", "meta.csv"]
    assert both["links"] and both["links"][0]["matched"] == 8


def test_bundle_rejects_unsafe_paths(server):
    app, port = server
    status, _ = upload(port, app, "../evil.csv", b"a,b\n1,2\n", bundle="new")
    assert status == 400


def test_levels_page_and_script(server):
    app, port = server
    status, page, res = request(port, "GET", "/levels")
    assert status == 200 and b"/levels.js" in page and b"googleapis" not in page
    assert "default-src 'self'" in res.getheader("Content-Security-Policy")
    status, js, res = request(port, "GET", "/levels.js")
    assert status == 200 and b"SockLevels" in js and "javascript" in res.getheader("Content-Type")
    status, index, _ = request(port, "GET", "/")
    assert b'src="/levels.js"' in index and b'data-m="levels"' in index


def test_zip_upload_opens_as_a_set_and_reports_skipped(server, tmp_path):
    import zipfile
    app, port = server
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("DM.csv", "USUBJID,AGE,ARM\n" + "".join(f"S-{i:03d},{40 + i % 30},{'AB'[i % 2]}\n" for i in range(30)))
        z.writestr("AE.csv", "USUBJID,AETERM\n" + "".join(f"S-{i % 20:03d},{'XYZ'[i % 3]}\n" for i in range(60)))
        z.writestr("SE.csv", "USUBJID,SESEQ\n")
    status, info = upload(port, app, "sdtm.zip", buf.getvalue())
    assert status == 200 and info["mode"] == "bundle" and len(info["datasets"]) == 2
    assert info["skipped"] == [["SE.csv", "it has column names but no rows"]]
    assert info["keys"][0]["column"] == "USUBJID"
    status, bad = upload(port, app, "notes.xml", b"<?xml version='1.0'?><x/>")
    assert status == 400 and "/" not in bad["error"].split(":", 1)[1]  # no temporary paths in messages


def test_stale_upload_folders_are_removed(tmp_path, monkeypatch):
    """Upload folders hold copies of real data: a folder whose server is gone (terminal
    closed, process killed) is removed when the next server starts; a running server's
    folder, and folders with no owner recorded, are left alone."""
    import os
    import tempfile
    from sockpuppet.ui import server as srv
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))
    dead, alive, unknown = (tmp_path / f"sockpuppet-ui-{n}" for n in ("dead", "alive", "unknown"))
    for d in (dead, alive, unknown):
        d.mkdir()
        (d / "upload.csv").write_text("a\n1\n")
    (dead / ".pid").write_text("999999")
    (alive / ".pid").write_text(str(os.getpid()))
    assert srv.remove_stale_uploads() == 1
    assert not dead.exists() and alive.exists() and unknown.exists()
