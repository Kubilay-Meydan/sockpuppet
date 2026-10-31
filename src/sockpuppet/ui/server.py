"""Local web UI: `sockpuppet ui`.

A small HTTP server on 127.0.0.1 (standard library only) serving one page and a
JSON API. Nothing leaves the machine: the page loads no external resources,
every API call carries a per-session token, and requests whose Host header is
not localhost are refused (DNS-rebinding protection). Uploaded files live in a
private temporary folder that is deleted when the server stops.
"""

from __future__ import annotations

import json
import secrets
import shutil
import tempfile
import threading
import time
import traceback
import webbrowser
from dataclasses import dataclass, field
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, urlparse

import pandas as pd

from .. import keystore
from ..config import ACTIONS, ALLOWED_ACTIONS, COLUMN_TYPES, ConfigError, PuppetConfig
from ..engine import default_config, make_puppet
from ..io import FORMATS, detect_format, read_table, to_text_frame, write_table
from ..report import build_report, render_html
from ..schema import EXAMPLES, SchemaError, generate_from_schema

HERE = Path(__file__).resolve().parent
SOCKI = HERE.parent  # socki-*.svg live next to the package modules
PREVIEW_ROWS = 50
PREVIEW_COLS = 80
MAX_UPLOAD = 2 * 1024 ** 3


@dataclass
class Session:
    id: str
    folder: Path
    name: str
    source: Path
    df: pd.DataFrame
    config: PuppetConfig
    layout: dict
    puppet: Path | None = None
    report: str | None = None
    created: bool = False  # made with "Create table"
    lock: threading.Lock = field(default_factory=threading.Lock)


class App:
    def __init__(self):
        self.token = secrets.token_urlsafe(24)
        self.tmp = Path(tempfile.mkdtemp(prefix="sockpuppet-ui-"))
        self.sessions: dict[str, Session] = {}

    def close(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    # --- helpers ---------------------------------------------------------------

    def new_session(self, name: str, source: Path, df: pd.DataFrame, created=False) -> Session:
        config, layout = default_config(df)
        sid = secrets.token_hex(8)
        session = Session(sid, source.parent, name, source, df, config, layout, created=created)
        self.sessions[sid] = session
        return session

    def describe(self, s: Session) -> dict:
        df = s.df
        cols = list(df.columns)
        shown = cols[:PREVIEW_COLS]
        head = df[shown].head(PREVIEW_ROWS)
        stats = []
        for spec in s.config.columns[:PREVIEW_COLS]:
            col = df[spec.name]
            stats.append({"missing": float(col.isna().mean()), "unique": int(col.nunique())})
        notes = []
        coded = [(c.name, c.params["missing_values"]) for c in s.config.columns if c.params.get("missing_values")]
        if coded:
            notes.append("codes: " + "; ".join(f"{n} uses {', '.join(v)} for missing" for n, v in coded[:4])
                         + ("…" if len(coded) > 4 else ""))
        return {
            "session": s.id, "name": s.name, "rows": len(df), "cols": len(cols), "shownCols": len(shown),
            "layout": s.layout, "config": s.config.to_dict(), "stats": stats, "created": s.created,
            "preview": {"columns": shown, "rows": head.astype(object).where(head.notna(), None).values.tolist()},
            "notes": notes,
        }

    def generate(self, s: Session, body: dict) -> dict:
        config = PuppetConfig.from_dict(body["config"])
        out_format = body.get("format") or s.source.suffix.lstrip(".") or "csv"
        suffix = {"csv": ".csv", "tsv": ".tsv", "xlsx": ".xlsx", "parquet": ".parquet"}.get(out_format, ".csv")
        stem = Path(s.name).name.split(".")[0] or "table"
        out = s.folder / f"{stem}.puppet{suffix}"
        start = time.perf_counter()
        key = keystore.load_secret_key()
        with s.lock:
            result = make_puppet(s.df, config, key)
            write_table(result.puppet, out, result.output_specs)
            report = build_report(s.df, result.puppet, config, key)
            s.config, s.puppet = config, out
            s.report = render_html(report, f"{s.name} → {out.name}")
        run_name = f"{out.name}-{datetime.now():%Y%m%d-%H%M%S}"
        mapping = {"source": s.name, "puppet": out.name, **result.mapping}
        run_dir = keystore.save_run(run_name, config.to_dict(), mapping)
        keystore.write_private(run_dir / "report.html", s.report)
        keystore.write_private(run_dir / "report.json", json.dumps(report, indent=1) + "\n")
        shown = list(result.puppet.columns[:PREVIEW_COLS])
        text = to_text_frame(result.puppet[shown].head(PREVIEW_ROWS), result.output_specs)
        p = report["privacy"]
        f = report["fidelity"]
        return {
            "seconds": round(time.perf_counter() - start, 1),
            "preview": {"columns": shown, "rows": text.astype(object).where(text.notna(), None).values.tolist()},
            "rows": len(result.puppet),
            "privacy": {"status": p["status"], "label": p["label"],
                        "checks": [{"name": c["name"], "status": c["status"], "detail": c["detail"]} for c in p["checks"]]},
            "fidelity": _fidelity_line(report),
            "fidelityStatus": f.get("column_status") or f.get("status"),
            "warnings": result.warnings,
            "download": f"/files/{s.id}/puppet?t={self.token}",
            "downloadName": out.name,
            "report": f"/files/{s.id}/report?t={self.token}",
            "runDir": str(run_dir),
        }


def _fidelity_line(report: dict) -> str:
    f = report["fidelity"]
    if report.get("kind") == "matrix":
        if f.get("level") == "shape":
            return (f"Distribution of gene means r = {f['distribution_mean_correlation']:.2f}; mean–variance trend "
                    f"r = {f['mean_variance_trend_correlation']:.2f}. Genes are decoupled at shape level.")
        return f"Gene means r = {f['gene_mean_correlation']:.2f}; variances r = {f['gene_variance_correlation']:.2f}."
    if not f.get("columns"):
        return "No columns to compare."
    assoc = f["associations"]
    tail = ("relationships between columns are not kept at this level" if assoc["status"] == "info"
            else f"relationships between columns off by {assoc['mean_abs_diff']:.2f} on average")
    return f"Columns look {f['similarity']:.0%} like the real ones; {tail}."


def make_handler(app: App, port: int):
    allowed_hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}

    class Handler(BaseHTTPRequestHandler):
        server_version = "SockPuppet"

        def log_message(self, *args):  # keep the terminal quiet
            pass

        # --- plumbing ------------------------------------------------------------
        def _host_ok(self) -> bool:
            if self.headers.get("Host") not in allowed_hosts:
                self.send_error(403, "This server only answers on localhost")
                return False
            return True

        def _send(self, code: int, body: bytes, ctype: str, extra: dict | None = None):
            headers = {"Content-Type": ctype, "Content-Length": str(len(body)), "Cache-Control": "no-store",
                       "X-Content-Type-Options": "nosniff", **(extra or {})}
            try:
                self.send_response(code)
                for k, v in headers.items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass  # the page went away mid-response (reload, navigation)

        def _json(self, code: int, obj):
            self._send(code, json.dumps(obj).encode(), "application/json")

        def _error(self, code: int, message: str):
            self._json(code, {"error": message})

        def _token_ok(self, given: str | None) -> bool:
            if not given or not secrets.compare_digest(given, app.token):
                self._error(403, "missing or wrong session token; reload the page")
                return False
            return True

        def _session(self, sid: str) -> Session | None:
            s = app.sessions.get(sid)
            if s is None:
                self._error(404, "this file is no longer open; drop it again")
            return s

        # --- GET -------------------------------------------------------------------
        def do_GET(self):
            if not self._host_ok():
                return
            url = urlparse(self.path)
            parts = [p for p in url.path.split("/") if p]
            query = parse_qs(url.query)
            if not parts:
                page = (HERE / "index.html").read_text().replace("__SP_TOKEN__", app.token)
                page = page.replace("__SP_FORMATS__", json.dumps(sorted(set(FORMATS))))
                return self._send(200, page.encode(), "text/html; charset=utf-8", {
                    "Content-Security-Policy": "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; "
                                               "script-src 'self' 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'"})
            if parts[0] == "socki" and len(parts) == 2 and parts[1] in ("resting.svg", "speaking.svg", "error.svg"):
                svg = (SOCKI / f"socki-{parts[1]}").read_bytes()
                return self._send(200, svg, "image/svg+xml", {"Cache-Control": "max-age=3600"})
            if parts[0] == "api" and parts[1:] == ["meta"]:
                return self._json(200, {"types": list(COLUMN_TYPES), "actions": list(ACTIONS),
                                        "allowed": {t: sorted(a) for t, a in ALLOWED_ACTIONS.items()},
                                        "schemaExamples": EXAMPLES})
            if parts[0] == "files" and len(parts) == 3:
                if not self._token_ok((query.get("t") or [None])[0]):
                    return
                s = self._session(parts[1])
                if s is None:
                    return
                if parts[2] == "puppet" and s.puppet and s.puppet.exists():
                    return self._send(200, s.puppet.read_bytes(), "application/octet-stream", {
                        "Content-Disposition": f"attachment; filename*=UTF-8''{quote(s.puppet.name)}"})
                if parts[2] == "report" and s.report:
                    return self._send(200, s.report.encode(), "text/html; charset=utf-8")
                return self._error(404, "nothing generated yet")
            self._error(404, "not found")

        # --- POST ------------------------------------------------------------------
        def do_POST(self):
            if not self._host_ok() or not self._token_ok(self.headers.get("X-SP-Token")):
                return
            url = urlparse(self.path)
            length = int(self.headers.get("Content-Length") or 0)
            if length > MAX_UPLOAD:
                return self._error(413, "files over 2 GB aren't supported in the UI; use the command line")
            try:
                if url.path == "/api/upload":
                    return self._upload(url, length)
                body = json.loads(self.rfile.read(length) or b"{}")
                if url.path == "/api/generate":
                    s = self._session(body.get("session", ""))
                    if s:
                        self._json(200, app.generate(s, body))
                elif url.path == "/api/create":
                    self._create(body)
                elif url.path == "/api/close":
                    s = app.sessions.pop(body.get("session", ""), None)
                    if s:
                        shutil.rmtree(s.folder, ignore_errors=True)
                    self._json(200, {"ok": True})
                else:
                    self._error(404, "not found")
            except (ConfigError, SchemaError, ValueError, KeyError) as e:
                self._error(400, str(e))
            except Exception as e:  # noqa: BLE001 - report anything to the page, details to the terminal
                traceback.print_exc()
                self._error(500, f"{type(e).__name__}: {e}")

        def _upload(self, url, length: int):
            name = Path((parse_qs(url.query).get("name") or ["table.csv"])[0]).name or "table.csv"
            folder = app.tmp / secrets.token_hex(8)
            folder.mkdir(mode=0o700)
            path = folder / name
            with open(path, "wb") as f:
                remaining = length
                while remaining > 0:
                    chunk = self.rfile.read(min(remaining, 1 << 20))
                    if not chunk:
                        break
                    f.write(chunk)
                    remaining -= len(chunk)
            try:
                detect_format(path, reading=True)
                df = read_table(path)
            except Exception as e:  # noqa: BLE001
                shutil.rmtree(folder, ignore_errors=True)
                return self._error(400, f"I couldn't read {name}: {e}")
            if df.shape[1] == 0 or len(df) == 0:
                shutil.rmtree(folder, ignore_errors=True)
                return self._error(400, f"{name} has no rows or no columns")
            self._json(200, app.describe(app.new_session(name, path, df)))

        def _create(self, body: dict):
            df = generate_from_schema(body.get("columns") or [], int(body.get("rows") or 100), int(body.get("seed") or 0))
            suffix = {"csv": ".csv", "tsv": ".tsv", "xlsx": ".xlsx", "parquet": ".parquet"}.get(body.get("format"), ".csv")
            folder = app.tmp / secrets.token_hex(8)
            folder.mkdir(mode=0o700)
            path = folder / f"{(body.get('name') or 'table').strip() or 'table'}{suffix}"
            write_table(df, path)
            s = app.new_session(path.name, path, df, created=True)
            s.puppet = path  # the made-up table is itself the download
            info = app.describe(s)
            info["download"] = f"/files/{s.id}/puppet?t={app.token}"
            info["downloadName"] = path.name
            self._json(200, info)

    return Handler


def serve(port: int = 8765, open_browser: bool = True) -> None:
    app = App()
    for candidate in range(port, port + 20):
        try:
            server = ThreadingHTTPServer(("127.0.0.1", candidate), make_handler(app, candidate))
            break
        except OSError:
            continue
    else:
        raise OSError(f"no free port between {port} and {port + 19}")
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"Sock Puppet UI at {url} (local only; Ctrl+C to stop)")
    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        server.server_close()
        app.close()
