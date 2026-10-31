import http.client
import json
import threading
from http.server import ThreadingHTTPServer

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
