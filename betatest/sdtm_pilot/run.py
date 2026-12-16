"""Real-life-size SDTM test: a whole study delivery through the web interface's API.

Part A ("delivery"): the complete CDISC pilot study (CDISCPILOT01) as published by PHUSE,
22 SAS transport domains plus define.xml, PDFs and a stylesheet, dropped as-is.
Part B ("phase3"): the same study scaled to phase-3 size (10 copies of every subject,
~3,060 subjects, ~2.9M rows), exported the way SAS/Excel users often get it: Windows-1252
CSV with degree signs in the units, zipped together with define.xml.

Usage (from the repo root):
    .venv/bin/python betatest/sdtm_pilot/run.py download   # fetch the delivery (157 MB)
    .venv/bin/python betatest/sdtm_pilot/run.py delivery
    .venv/bin/python betatest/sdtm_pilot/run.py phase3

Downloads and puppets stay in data/ and out/ (git-ignored); results/ holds the summaries.
"""

import io
import json
import os
import re
import resource
import sys
import threading
import time
import urllib.request
import zipfile
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
os.environ["SOCKPUPPET_HOME"] = str(HERE.parent / ".home")
sys.path.insert(0, str(HERE.parents[1] / "src"))
from sockpuppet.io import read_table  # noqa: E402
from sockpuppet.ui.server import App, make_handler  # noqa: E402

SOURCE = "https://raw.githubusercontent.com/phuse-org/phuse-scripts/master/data/sdtm/cdiscpilot01/"
DOMAINS = ["ae", "cm", "dm", "ds", "ex", "lb", "mh", "qs", "relrec", "sc", "se", "suppae", "suppdm", "suppds",
           "supplb", "sv", "ta", "te", "ti", "ts", "tv", "vs"]
EXTRAS = ["define.xml", "define.pdf", "blankcrf.pdf", "define-v1-updated-html.xsl"]
DELIVERY = HERE / "data" / "delivery"
COPIES = 10


def download():
    DELIVERY.mkdir(parents=True, exist_ok=True)
    for name in [f"{d}.xpt" for d in DOMAINS] + EXTRAS:
        if not (DELIVERY / name).exists():
            urllib.request.urlretrieve(SOURCE + name, DELIVERY / name)
            print("downloaded", name)


# --- the phase-3 sized export ---------------------------------------------------------

def phase3_zip() -> Path:
    """10 copies of every subject with new IDs, results jittered by up to ±3% so copies
    aren't duplicates, written as Windows-1252 CSV with °C/°F units, zipped with define.xml."""
    out = HERE / "data" / "phase3.zip"
    if out.exists():
        return out
    rng = np.random.default_rng(0)
    buf = zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED)
    for d in DOMAINS:
        df = read_table(DELIVERY / f"{d}.xpt").astype(object)
        if "USUBJID" in df.columns:
            parts = []
            for k in range(COPIES):
                c = df.copy()
                c["USUBJID"] = c["USUBJID"].map(lambda u: None if u is None or pd.isna(u) else f"{k + 1:02d}{str(u)[2:]}")
                if "SUBJID" in c.columns:
                    c["SUBJID"] = c["SUBJID"].map(lambda s: None if s is None or pd.isna(s) else f"{k}{s}")
                for col in [x for x in c.columns if x.endswith(("STRESN", "ORRES", "STRESC"))]:
                    num = pd.to_numeric(c[col], errors="coerce")
                    jitter = num * (1 + rng.uniform(-0.03, 0.03, len(num)))
                    whole = num.dropna().mod(1).eq(0).all()
                    c[col] = np.where(num.notna(), (jitter.round(0) if whole else jitter.round(1)).astype(str), c[col])
                    c[col] = c[col].str.replace(r"\.0$", "", regex=True) if whole else c[col]
                parts.append(c)
            df = pd.concat(parts, ignore_index=True)
        for col in [x for x in df.columns if x.endswith(("ORRESU", "STRESU"))]:
            df[col] = df[col].replace({"C": "°C", "F": "°F"})
        buf.writestr(f"{d.upper()}.csv", df.to_csv(index=False).encode("cp1252"))
        print(f"phase3 {d.upper():7s} {len(df):>9,} rows")
    buf.write(DELIVERY / "define.xml", "define.xml")
    buf.close()
    return out


# --- the app, in process -----------------------------------------------------------------

CLIENTS: list = []


class Client:
    def __init__(self):
        self.app = App()
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), None)
        self.port = httpd.server_address[1]
        httpd.RequestHandlerClass = make_handler(self.app, self.port)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()

    def call(self, method, path, body=None, ctype="application/octet-stream"):
        c = HTTPConnection("127.0.0.1", self.port, timeout=3600)
        c.request(method, path, body, {"Host": f"127.0.0.1:{self.port}", "X-SP-Token": self.app.token, "Content-Type": ctype})
        r = c.getresponse()
        data = r.read()
        return r.status, data

    def json(self, path, obj=None, raw=None, name=None):
        if raw is not None:
            st, data = self.call("POST", path, raw)
        else:
            st, data = self.call("POST", path, json.dumps(obj).encode(), "application/json")
        out = json.loads(data)
        if st != 200:
            raise SystemExit(f"{path}: {st} {out}")
        return out


def shape(v: str) -> str:
    """The format of a value: digits -> 9, letters -> A (2014-01-02T11:45 -> 9999-99-99A99:99)."""
    return re.sub(r"[A-Za-z]", "A", re.sub(r"\d", "9", v))


def peak_mb() -> int:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(rss / 1e6) if sys.platform == "darwin" else int(rss / 1e3)


def run(part: str):
    t0 = time.perf_counter()
    client = Client()
    CLIENTS.append(client)
    lines = []
    say = lambda s="": (print(s), lines.append(s))  # noqa: E731
    say(f"# SDTM {part} test")
    # 1. Drop the files, the way the app uploads them.
    t = time.perf_counter()
    if part == "delivery":
        sid = "new"
        for f in sorted(DELIVERY.iterdir()):
            sid = client.json(f"/api/upload?bundle={sid}&name={f.name}", raw=f.read_bytes())["session"]
        info = client.json("/api/bundle/open", {"session": sid})
        source_name = "the delivery folder (22 .xpt domains + define.xml, 2 PDFs, 1 .xsl)"
    else:
        z = phase3_zip()
        info = client.json("/api/upload?name=phase3.zip", raw=z.read_bytes())
        source_name = f"phase3.zip ({z.stat().st_size / 1e6:.0f} MB: 22 Windows-1252 CSVs + define.xml)"
    open_s = time.perf_counter() - t
    ds = info["datasets"]
    say(f"Dropped {source_name}.")
    say(f"Opened {len(ds)} tables, {sum(d['rows'] for d in ds):,} rows, in {open_s:.1f} s.")
    say("Left out: " + "; ".join(f"{n} ({why})" for n, why in info["skipped"]))
    say("Shared IDs: " + "; ".join(f"{k['column']} in {len(k['tables'])} tables ({k['values']:,} values)" for k in info["keys"]))
    # 2. Types of the columns that matter in SDTM
    say("\n## Types")
    interesting = re.compile(r"^(USUBJID|SUBJID|SITEID|STUDYID|DOMAIN|IDVAR|IDVARVAL|QNAM|QVAL|RELID|VISITNUM|VISIT)$|SEQ$|DTC$|DY$|STRESN$|ORRES$|TESTCD$")
    types = {}
    for d in ds:
        for c in d["config"]["columns"]:
            if interesting.search(c["name"]):
                types.setdefault(f"{c['name']}: {c['type']}/{c['action']}", []).append(d["name"].split(".")[0].upper())
    for k in sorted(types):
        say(f"- {k}  ({', '.join(sorted(types[k])[:8])}{'…' if len(types[k]) > 8 else ''})")
    # 3. Make all puppets (default level for every domain)
    configs = {str(d["index"]): d["config"] for d in ds}
    t = time.perf_counter()
    made = client.json("/api/bundle/generate", {"session": info["session"], "configs": configs, "formats": {}, "groupColumn": ""})
    gen_s = time.perf_counter() - t
    say(f"\n## Puppets\nMade {len(made['results'])} puppets in {gen_s:.0f} s; peak memory {peak_mb():,} MB.")
    st, zbytes = client.call("GET", made["download"])
    out = HERE / "out" / part
    out.mkdir(parents=True, exist_ok=True)
    (out / "bundle.puppet.zip").write_bytes(zbytes)
    zf = zipfile.ZipFile(io.BytesIO(zbytes))
    for r, d in zip(made["results"], ds):
        st, html = client.call("GET", r["report"])
        (out / f"{d['name'].split('.')[0]}.report.html").write_bytes(html)
    # 4. Checks, domain by domain
    say("\n## Checks per domain\n")
    say("| domain | rows real → puppet | level | privacy | USUBJID in DM puppet | real IDs kept | date formats kept | notes |")
    say("|---|---|---|---|---|---|---|---|")
    real_tables = {}
    for d in ds:
        stem = d["name"].split(".")[0]
        path = DELIVERY / f"{stem.lower()}.xpt"
        real_tables[stem.upper()] = read_table(path) if part == "delivery" else None
    zipped = None if part == "delivery" else zipfile.ZipFile(HERE / "data" / "phase3.zip")
    real = lambda stem: real_tables[stem] if part == "delivery" else read_table_zip(zipped, f"{stem}.csv")  # noqa: E731
    puppets = {}
    for name in zf.namelist():
        if name.endswith(".csv"):
            puppets[name.split(".")[0].upper()] = pd.read_csv(zf.open(name), dtype=str, keep_default_na=False, na_values=[""])
    dm_ids = set(puppets["DM"]["USUBJID"].dropna())
    real_dm_ids = set(real("DM")["USUBJID"].dropna())
    summary = {"part": part, "open_s": round(open_s, 1), "generate_s": round(gen_s), "peak_mb": peak_mb(),
               "tables": len(ds), "rows": sum(d["rows"] for d in ds), "skipped": info["skipped"], "domains": {}}
    for r, d in zip(made["results"], ds):
        stem = d["name"].split(".")[0].upper()
        pup, rl = puppets[stem], real(stem)
        notes = []
        in_dm = kept = "–"
        if "USUBJID" in pup:
            ids = set(pup["USUBJID"].dropna())
            in_dm = f"{len(ids & dm_ids)}/{len(ids)}"
            kept = str(len(ids & real_dm_ids))
        date_cols = [c for c in rl.columns if c.endswith("DTC")]
        lost = []
        for c in date_cols:
            if c in pup:
                rs = {shape(v) for v in rl[c].dropna().astype(str).unique()}
                ps = {shape(v) for v in pup[c].dropna().astype(str).unique()}
                if ps - rs:
                    lost.append(f"{c}: {sorted(ps - rs)[:2]}")
        dates = "yes" if date_cols and not lost else ("–" if not date_cols else "no: " + "; ".join(lost))
        level = next(x for x in ds if x["index"] == r["index"])["config"]["fidelity"]
        for w in r["warnings"][:2]:
            notes.append(w[:90])
        say(f"| {stem} | {len(rl):,} → {len(pup):,} | {level} | {r['privacy']['label']} | {in_dm} | {kept} | {dates} | {'; '.join(notes)} |")
        summary["domains"][stem] = {"rows_real": len(rl), "rows_puppet": len(pup), "privacy": r["privacy"]["label"],
                                    "usubjid_in_dm": in_dm, "real_ids_kept": kept, "dates": dates,
                                    "checks": [c for c in r["privacy"]["checks"] if c["status"] != "good"]}
    # 5. Cross-table references beyond USUBJID (SUPP--/RELREC point at --SEQ rows)
    say("\n## References between tables")
    for supp in [s for s in puppets if s.startswith("SUPP")]:
        parent = supp[4:]
        p, s = puppets.get(parent), puppets[supp]
        if p is None or f"{parent}SEQ" not in p or "IDVARVAL" not in s:
            continue
        keys = set(zip(p["USUBJID"], p[f"{parent}SEQ"].astype(str)))
        rows = s[s["IDVAR"] == f"{parent}SEQ"] if "IDVAR" in s else s
        hit = sum((u, v) in keys for u, v in zip(rows["USUBJID"], rows["IDVARVAL"].astype(str)))
        rl, rp = real(supp), real(parent)
        rkeys = set(zip(rp["USUBJID"], rp[f"{parent}SEQ"].astype(str)))
        rrows = rl[rl["IDVAR"] == f"{parent}SEQ"] if "IDVAR" in rl else rl
        rhit = sum((u, v) in rkeys for u, v in zip(rrows["USUBJID"], rrows["IDVARVAL"].astype(str)))
        say(f"- {supp} → {parent} by USUBJID + {parent}SEQ: real {rhit}/{len(rrows)}, puppet {hit}/{len(rows)} rows find their parent record")
    summary["seconds_total"] = round(time.perf_counter() - t0)
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / f"{part}.md").write_text("\n".join(lines) + "\n")
    (HERE / "results" / f"{part}.json").write_text(json.dumps(summary, indent=1, default=str))
    print(f"\nwrote results/{part}.md")


def read_table_zip(zf: zipfile.ZipFile, name: str) -> pd.DataFrame:
    return pd.read_csv(zf.open(name), dtype=str, encoding="cp1252", keep_default_na=False, na_values=[""])


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "delivery"
    if what == "download":
        download()
    else:
        try:
            run(what)
        finally:
            CLIENTS and CLIENTS[-1].app.close()  # the app's upload folder holds copies of the data
