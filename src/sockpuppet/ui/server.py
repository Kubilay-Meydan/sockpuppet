"""Local web UI: `sockpuppet ui`.

A small HTTP server on 127.0.0.1 (standard library only) serving one page and a
JSON API. Nothing leaves the machine: the page loads no external resources,
every API call carries a per-session token, and requests whose Host header is
not localhost are refused (DNS-rebinding protection). Uploaded files live in a
private temporary folder that is deleted when the server stops.

A session holds one dataset (a table or an omics matrix) or a bundle of several
linked ones (multi-omics: metadata plus matrices).
"""

from __future__ import annotations

import json
import os
import secrets
import signal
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

import numpy as np

from .. import __version__, keystore
from ..config import ACTIONS, ALLOWED_ACTIONS, COLUMN_TYPES, ConfigError, PuppetConfig
from ..datasets import (Dataset, Made, as_omics, as_table, default_output_name, detect_links, group_candidates,
                        key_columns, load, load_many, make, make_bundle, output_formats, person_key, save, save_bundle,
                        shared_ids, unreadable_reason)
from ..dp import detect_unit
from ..io import UnsupportedData, to_text_frame, write_table
from ..omics import MODELS, sample_groups
from ..omics_io import LABELS, OmicsFormatError
from ..report import render_html
from ..schema import EXAMPLES, SchemaError, generate_from_schema

HERE = Path(__file__).resolve().parent
SOCKI = HERE.parent  # socki-*.svg live next to the package modules
PREVIEW_ROWS = 50
PREVIEW_COLS = 80
MAX_SAMPLES_LISTED = 2000
MAX_UPLOAD = 4 * 1024 ** 3
USER_ERRORS = (ConfigError, SchemaError, ValueError, KeyError, UnsupportedData, OmicsFormatError)
TABLE_LABELS = {"csv": "CSV", "tsv": "TSV", "xlsx": "Excel", "parquet": "Parquet", "feather": "Feather",
                "jsonl": "JSON lines", "txt": "text"}


@dataclass
class Session:
    id: str
    folder: Path
    kind: str                                   # "dataset" | "bundle"
    datasets: list[Dataset] = field(default_factory=list)
    files: list[tuple[Path, str]] = field(default_factory=list)   # bundle uploads before opening
    links: list[dict] = field(default_factory=list)
    keys: list[dict] = field(default_factory=list)      # ID columns shared by tables (USUBJID, ...)
    skipped: list[tuple[str, str]] = field(default_factory=list)  # files left out, with the reason
    outputs: dict[int, Path] = field(default_factory=dict)
    reports: dict[int, str] = field(default_factory=dict)
    bundle_zip: Path | None = None
    created: bool = False
    lock: threading.Lock = field(default_factory=threading.Lock)


def _fmt_label(fmt: str) -> str:
    return LABELS.get(fmt) or TABLE_LABELS.get(fmt, fmt)


def _cells(frame) -> list:
    return frame.astype(object).where(frame.notna(), None).values.tolist()


def _matrix_preview(data, k_samples: int = 8, k_features: int = 30) -> dict:
    """First features (rows) x first samples, with the feature annotations in front."""
    k = min(k_samples, data.shape[0])
    block = data.values[:k, :k_features]
    block = block.toarray() if hasattr(block, "toarray") else np.asarray(block)
    feats = data.features.head(k_features)
    feats = feats.astype(object).where(feats.notna(), None)
    rows = [list(feats.iloc[r]) + [None if np.isnan(v) else float(v) for v in block[:, r]]
            for r in range(min(k_features, data.shape[1]))]
    return {"columns": list(data.features.columns) + list(data.samples[:k]), "rows": rows,
            "annotationCols": data.features.shape[1]}


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except OSError:  # exists, owned by someone else
        return True


def remove_stale_uploads() -> int:
    """Upload folders of UI servers that are no longer running (closed terminal, killed
    process): they hold copies of real data, so they go as soon as the next server starts."""
    removed = 0
    for folder in Path(tempfile.gettempdir()).glob("sockpuppet-ui-*"):
        try:
            pid = int((folder / ".pid").read_text())
        except (OSError, ValueError):
            pid = None
        if pid is None or _alive(pid):  # no owner recorded (older version) or still running: left alone
            continue
        shutil.rmtree(folder, ignore_errors=True)
        removed += 1
    return removed


class App:
    def __init__(self):
        self.token = secrets.token_urlsafe(24)
        self.tmp = Path(tempfile.mkdtemp(prefix="sockpuppet-ui-"))
        (self.tmp / ".pid").write_text(str(os.getpid()))
        self.sessions: dict[str, Session] = {}

    def close(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def new_session(self, kind: str) -> Session:
        sid = secrets.token_hex(8)
        folder = self.tmp / sid
        folder.mkdir(mode=0o700)
        session = Session(sid, folder, kind)
        self.sessions[sid] = session
        return session

    def url(self, s: Session, what: str, i: int | None = None) -> str:
        return f"/files/{s.id}/{what}?t={self.token}" + (f"&i={i}" if i is not None else "")

    # --- descriptions --------------------------------------------------------------

    def describe(self, s: Session) -> dict:
        if s.kind == "dataset":
            return {"session": s.id, "mode": s.datasets[0].kind, "created": s.created,
                    "skipped": [list(x) for x in s.skipped], **self.describe_dataset(s, 0)}
        links = [{"omics": link["omics"], "table": link["table"], "column": link["column"],
                  "matched": link["matched"], "samples": link["samples"],
                  "groupCandidates": group_candidates(s.datasets, link)} for link in s.links]
        keys = [{"column": k["column"], "tables": k["tables"], "values": k["values"], "person": bool(k.get("person")),
                 "columns": {str(i): c for i, c in key_columns(k).items()}} for k in s.keys]
        described = [self.describe_dataset(s, i) for i in range(len(s.datasets))]
        person = person_key(s.keys)
        if person:  # the person column of each file, as the set sees it
            for i, c in key_columns(person).items():
                described[i]["personColumn"] = c
        return {"session": s.id, "mode": "bundle", "name": f"{len(s.datasets)} files",
                "datasets": described, "links": links, "keys": keys, "skipped": [list(x) for x in s.skipped]}

    def describe_dataset(self, s: Session, i: int) -> dict:
        ds = s.datasets[i]
        base = {"index": i, "name": ds.name, "kind": ds.kind, "rows": ds.rows, "cols": ds.cols,
                "sourceFormat": ds.source_format, "formatLabel": _fmt_label(ds.source_format),
                "outputs": [[f, label] for f, label in output_formats(ds)], "config": ds.config.to_dict()}
        return {**base, **(self._describe_table(ds) if ds.kind == "table" else self._describe_omics(ds))}

    def _describe_table(self, ds: Dataset) -> dict:
        df = ds.df
        shown = list(df.columns[:PREVIEW_COLS])
        stats = [{"missing": float(df[c.name].isna().mean()), "unique": int(df[c.name].nunique())}
                 for c in ds.config.columns[:PREVIEW_COLS]]
        coded = [(c.name, c.params["missing_values"]) for c in ds.config.columns if c.params.get("missing_values")]
        notes = []
        if coded:
            notes.append("codes: " + "; ".join(f"{n} uses {', '.join(v)} for missing" for n, v in coded[:4])
                         + ("…" if len(coded) > 4 else ""))
        return {"shownCols": len(shown), "stats": stats, "notes": notes, "personColumn": detect_unit(df, ds.config),
                "preview": {"columns": shown, "rows": _cells(df[shown].head(PREVIEW_ROWS))}}

    def _describe_omics(self, ds: Dataset) -> dict:
        d, m = ds.data, ds.config.matrix
        values = d.values
        lib = np.asarray(values.sum(axis=1)).ravel()
        nonzero = np.asarray((values != 0).sum(axis=1)).ravel() if d.sparse else (np.nan_to_num(values) != 0).sum(axis=1)
        groups = sample_groups(d, m)
        n_list = min(len(d.samples), MAX_SAMPLES_LISTED)
        samples = [{"name": d.samples[j], "group": str(groups[j]), "lib": float(lib[j]),
                    "zeros": float(1 - nonzero[j] / max(d.shape[1], 1))} for j in range(n_list)]
        info = None
        if d.sample_info is not None:
            info = {"columns": list(d.sample_info.columns), "rows": _cells(d.sample_info.head(PREVIEW_ROWS))}
        notes = []
        if ds.config.fidelity == "shape" and len(d.samples) < 100:
            notes.append(f"with {len(d.samples)} samples I start at Shape: gene-specific values from so few samples "
                         "would identify them")
        return {"samples": samples, "samplesListed": n_list, "featurePreview": _matrix_preview(d),
                "sampleInfo": info, "sparse": d.sparse, "notes": notes, "models": list(MODELS),
                "groupCandidates": m.get("group_candidates") or [], "layout": ds.layout}

    # --- making --------------------------------------------------------------------

    def _result(self, s: Session, i: int, made: Made, out: Path, seconds: float) -> dict:
        report = made.report
        p, f = report["privacy"], report["fidelity"]
        if made.dataset.kind == "table":
            shown = list(made.puppet.columns[:PREVIEW_COLS])
            text = to_text_frame(made.puppet[shown].head(PREVIEW_ROWS), made.output_specs)
            preview, rows = {"columns": shown, "rows": _cells(text)}, len(made.puppet)
        else:
            preview, rows = _matrix_preview(made.puppet), made.puppet.shape[0]
        return {
            "index": i, "seconds": round(seconds, 1), "preview": preview, "rows": rows,
            "privacy": {"status": p["status"], "label": p["label"],
                        "checks": [{"name": c["name"], "status": c["status"], "detail": c["detail"]} for c in p["checks"]]},
            "fidelity": _fidelity_line(report), "fidelityStatus": f.get("column_status") or f.get("status"),
            "warnings": made.warnings, "download": self.url(s, "puppet", i), "downloadName": out.name,
            "report": self.url(s, "report", i),
        }

    def _store(self, s: Session, i: int, made: Made, fmt: str) -> Path:
        out = s.folder / "out" / default_output_name(made.dataset, fmt)
        out.parent.mkdir(exist_ok=True)
        save(made, out, fmt)
        s.outputs[i] = out
        s.reports[i] = render_html(made.report, f"{made.dataset.name} → {out.name}")
        run = keystore.save_run(f"{out.name}-{datetime.now():%Y%m%d-%H%M%S}", made.dataset.config.to_dict(),
                                {"source": made.dataset.name, "puppet": out.name, **made.mapping})
        keystore.write_private(run / "report.html", s.reports[i])
        keystore.write_private(run / "report.json", json.dumps(made.report, indent=1, default=str) + "\n")
        return out

    def generate(self, s: Session, body: dict) -> dict:
        i = int(body.get("index", 0))
        ds = s.datasets[i]
        config = PuppetConfig.from_dict(body["config"])
        fmt = body.get("format") or output_formats(ds)[0][0]
        if fmt not in dict(output_formats(ds)):
            raise ValueError(f"{ds.name} can't be saved as {fmt}")
        start = time.perf_counter()
        with s.lock:
            ds.config = config
            made = make(ds, config, keystore.load_secret_key())
            out = self._store(s, i, made, fmt)
        return self._result(s, i, made, out, time.perf_counter() - start)

    def generate_bundle(self, s: Session, body: dict) -> dict:
        start = time.perf_counter()
        configs, formats = body.get("configs") or {}, body.get("formats") or {}
        group = body.get("groupColumn") or None
        with s.lock:
            for key, cfg in configs.items():
                s.datasets[int(key)].config = PuppetConfig.from_dict(cfg)
            made = make_bundle(s.datasets, s.links, group, keystore.load_secret_key(), s.keys)
            results, fmts = [], {}
            for i, m in enumerate(made):
                fmt = formats.get(str(i)) or output_formats(m.dataset)[0][0]
                fmts[i] = fmt
                results.append(self._result(s, i, m, self._store(s, i, m, fmt), 0))
            s.bundle_zip = s.folder / "out" / "bundle.puppet.zip"
            save_bundle(made, s.bundle_zip, fmts)
        return {"seconds": round(time.perf_counter() - start, 1), "results": results,
                "download": self.url(s, "bundle"), "downloadName": s.bundle_zip.name}

    def convert(self, s: Session, body: dict) -> dict:
        i = int(body.get("index", 0))
        with s.lock:
            ds = s.datasets[i]
            s.datasets[i] = as_table(ds) if body.get("to") == "table" else as_omics(ds, body.get("axis", "rows"))
            if s.kind == "bundle":
                s.links, s.keys = detect_links(s.datasets), shared_ids(s.datasets)
        return self.describe(s)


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
            self._send(code, json.dumps(obj, default=str).encode(), "application/json")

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

        def _file(self, path: Path, name: str, ctype: str = "application/octet-stream"):
            self._send(200, path.read_bytes(), ctype,
                       {"Content-Disposition": f"attachment; filename*=UTF-8''{quote(name)}"})

        # --- GET -------------------------------------------------------------------
        def do_GET(self):
            if not self._host_ok():
                return
            url = urlparse(self.path)
            parts = [p for p in url.path.split("/") if p]
            query = parse_qs(url.query)
            csp = {"Content-Security-Policy": "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; "
                                              "script-src 'self' 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'"}
            if not parts:
                page = (HERE / "index.html").read_text().replace("__SP_TOKEN__", app.token)
                return self._send(200, page.encode(), "text/html; charset=utf-8", csp)
            if parts == ["levels"]:  # explainer page for the fidelity levels
                return self._send(200, (HERE / "levels.html").read_bytes(), "text/html; charset=utf-8", csp)
            if parts == ["levels.js"]:
                return self._send(200, (HERE / "levels.js").read_bytes(), "text/javascript; charset=utf-8")
            if parts[0] == "socki" and len(parts) == 2 and parts[1] in ("resting.svg", "speaking.svg", "error.svg"):
                svg = (SOCKI / f"socki-{parts[1]}").read_bytes()
                return self._send(200, svg, "image/svg+xml", {"Cache-Control": "max-age=3600"})
            if parts[0] == "api" and parts[1:] == ["meta"]:
                return self._json(200, {"types": list(COLUMN_TYPES), "actions": list(ACTIONS),
                                        "allowed": {t: sorted(a) for t, a in ALLOWED_ACTIONS.items()},
                                        "schemaExamples": EXAMPLES, "home": str(keystore.home()),
                                        "version": __version__, "formats": LABELS})
            if parts[0] == "files" and len(parts) == 3:
                if not self._token_ok((query.get("t") or [None])[0]):
                    return
                s = self._session(parts[1])
                if s is None:
                    return
                i = int((query.get("i") or ["0"])[0])
                if parts[2] == "puppet" and i in s.outputs and s.outputs[i].exists():
                    return self._file(s.outputs[i], s.outputs[i].name)
                if parts[2] == "report" and i in s.reports:
                    return self._send(200, s.reports[i].encode(), "text/html; charset=utf-8")
                if parts[2] == "bundle" and s.bundle_zip and s.bundle_zip.exists():
                    return self._file(s.bundle_zip, s.bundle_zip.name, "application/zip")
                return self._error(404, "nothing generated yet")
            self._error(404, "not found")

        # --- POST ------------------------------------------------------------------
        def do_POST(self):
            if not self._host_ok() or not self._token_ok(self.headers.get("X-SP-Token")):
                return
            url = urlparse(self.path)
            length = int(self.headers.get("Content-Length") or 0)
            if length > MAX_UPLOAD:
                return self._error(413, "files over 4 GB aren't supported in the UI; use the command line")
            try:
                if url.path == "/api/upload":
                    return self._upload(url, length)
                body = json.loads(self.rfile.read(length) or b"{}")
                if url.path == "/api/quit":
                    self._json(200, {"ok": True})
                    threading.Thread(target=self.server.shutdown, daemon=True).start()
                    return
                if url.path == "/api/create":
                    return self._create(body)
                if url.path == "/api/close":
                    s = app.sessions.pop(body.get("session", ""), None)
                    if s:
                        shutil.rmtree(s.folder, ignore_errors=True)
                    return self._json(200, {"ok": True})
                s = self._session(body.get("session", ""))
                if s is None:
                    return
                if url.path == "/api/generate":
                    self._json(200, app.generate(s, body))
                elif url.path == "/api/bundle/open":
                    self._open_bundle(s)
                elif url.path == "/api/bundle/generate":
                    self._json(200, app.generate_bundle(s, body))
                elif url.path == "/api/convert":
                    self._json(200, app.convert(s, body))
                elif url.path == "/api/remove":
                    with s.lock:
                        s.datasets.pop(int(body["index"]))
                        s.links, s.keys = detect_links(s.datasets), shared_ids(s.datasets)
                    self._json(200, app.describe(s))
                else:
                    self._error(404, "not found")
            except USER_ERRORS as e:
                self._error(400, str(e))
            except Exception as e:  # noqa: BLE001 - report anything to the page, details to the terminal
                traceback.print_exc()
                self._error(500, f"{type(e).__name__}: {e}")

        def _receive(self, folder: Path, name: str, length: int) -> Path:
            path = folder / "in" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "wb") as f:
                remaining = length
                while remaining > 0:
                    chunk = self.rfile.read(min(remaining, 1 << 20))
                    if not chunk:
                        break
                    f.write(chunk)
                    remaining -= len(chunk)
            return path

        def _upload(self, url, length: int):
            query = parse_qs(url.query)
            raw_name = (query.get("name") or ["table.csv"])[0]
            name = Path(raw_name).name or "table.csv"
            bundle = (query.get("bundle") or [None])[0]
            if bundle:  # several files: store now, open together with /api/bundle/open
                s = app.new_session("bundle") if bundle == "new" else self._session(bundle)
                if s is None:
                    return
                # Files from a dropped folder keep their relative path, so a 10x folder stays together.
                parts = [p for p in Path(raw_name.replace("\\", "/")).parts if p not in ("", "/", ".")]
                if any(p == ".." for p in parts) or Path(raw_name).is_absolute():
                    return self._error(400, f"unsafe file name: {raw_name}")
                rel = Path(*parts) if len(parts) > 1 else Path(f"{len(s.files):03d}-{name}")
                path = self._receive(s.folder, str(rel), length)
                s.files.append((path, str(rel) if len(parts) > 1 else name))
                return self._json(200, {"session": s.id, "files": [n for _, n in s.files]})
            s = app.new_session("dataset")
            path = self._receive(s.folder, name, length)
            if name.lower().endswith((".zip", ".tar", ".tar.gz", ".tgz")):  # a set of files, or one 10x matrix
                s.files.append((path, name))
                return self._open_bundle(s)
            try:
                ds = load(path, name)
            except Exception as e:  # noqa: BLE001
                app.sessions.pop(s.id, None)
                shutil.rmtree(s.folder, ignore_errors=True)
                return self._error(400, f"I couldn't read {name}: {unreadable_reason(path, e)}")
            s.datasets = [ds]
            s.files.append((path, name))  # so files added later can join it in a bundle
            self._json(200, app.describe(s))

        def _open_bundle(self, s: Session):
            try:
                with s.lock:
                    s.skipped = []
                    s.datasets = load_many([p for p, _ in s.files], [n for _, n in s.files], s.skipped)
                    s.links, s.keys = detect_links(s.datasets), shared_ids(s.datasets)
            except Exception as e:  # noqa: BLE001
                return self._error(400, f"I couldn't open these files: {str(e).replace(str(s.folder), '')}")
            if not s.datasets:
                why = "; ".join(f"{n}: {r}" for n, r in s.skipped[:4])
                return self._error(400, f"none of these files had data I can read ({why})" if why else
                                   "none of these files had data I can read")
            # One dataset (e.g. a set of per-sample files merged into one matrix) or several linked ones
            s.kind = "dataset" if len(s.datasets) == 1 else "bundle"
            s.created = False
            self._json(200, app.describe(s))

        def _create(self, body: dict):
            df = generate_from_schema(body.get("columns") or [], int(body.get("rows") or 100), int(body.get("seed") or 0))
            fmt = body.get("format") if body.get("format") in ("csv", "tsv", "xlsx", "parquet", "feather", "jsonl") else "csv"
            s = app.new_session("dataset")
            name = f"{(body.get('name') or 'table').strip() or 'table'}.{fmt}"
            path = s.folder / name
            write_table(df, path)
            s.datasets = [load(path, name)]
            s.files.append((path, name))
            s.created = True
            s.outputs[0] = path  # the made-up table is itself the download
            info = app.describe(s)
            info["download"] = app.url(s, "puppet", 0)
            info["downloadName"] = path.name
            self._json(200, info)

    return Handler


def serve(port: int = 8765, open_browser: bool = True) -> None:
    remove_stale_uploads()
    app = App()

    def stop(signum, frame):  # closing the terminal or `kill` cleans up like Ctrl+C
        raise KeyboardInterrupt
    for sig in (signal.SIGTERM, getattr(signal, "SIGHUP", None)):
        if sig is not None:
            signal.signal(sig, stop)
    for candidate in range(port, port + 20):
        try:
            server = ThreadingHTTPServer(("127.0.0.1", candidate), make_handler(app, candidate))
            break
        except OSError:
            continue
    else:
        raise OSError(f"no free port between {port} and {port + 19}")
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"Sock Puppet UI at {url} (local only; Ctrl+C to stop)", flush=True)
    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        server.server_close()
        app.close()
