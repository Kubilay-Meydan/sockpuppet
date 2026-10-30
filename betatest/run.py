"""Beta test: run Sock Puppet on public tables from papers, each with a different method.

Usage (from the repo root):  .venv/bin/python betatest/run.py [case ...]

Each case folder gets: data/ (the download), config.json, the puppet, log.txt
(the CLI output), report.html/json, and checks.txt (edge-case checks).
Keys and run records go to betatest/.home, not ~/.sockpuppet.
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SP = str(HERE.parent / ".venv" / "bin" / "sockpuppet")
os.environ["SOCKPUPPET_HOME"] = str(HERE / ".home")
sys.path.insert(0, str(HERE.parent / "src"))
from sockpuppet.io import read_table  # noqa: E402


def sh(*args) -> str:
    r = subprocess.run([SP, *args], capture_output=True, text=True)
    return f"$ sockpuppet {' '.join(args)}\n{r.stdout}{r.stderr}(exit {r.returncode})\n"


def init_config(case: Path, src: Path) -> dict:
    sh("init", str(src), "-o", str(case / "config.json"))
    return json.loads((case / "config.json").read_text())


def col(cfg: dict, name: str) -> dict:
    return next(c for c in cfg["columns"] if c["name"] == name)


def run(case: Path, src: Path, cfg: dict, out_name: str, *extra) -> str:
    (case / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    log = sh("inspect", str(src)) + "\n" + sh("make", str(src), "-c", str(case / "config.json"),
                                             "-o", str(case / out_name), *extra)
    (case / "log.txt").write_text(log)
    runs = sorted((HERE / ".home" / "runs").glob(f"{out_name}-*"))
    if runs:
        for f in ("report.html", "report.json"):
            if (runs[-1] / f).exists():
                shutil.copy(runs[-1] / f, case / f)
    return log


def checks(case: Path, lines: list[str]) -> None:
    (case / "checks.txt").write_text("\n".join(lines) + "\n")
    print(f"--- {case.name}"); print("\n".join(lines))


# --- cases -------------------------------------------------------------------

def heart_failure():
    """Joint fidelity, generalize age into bins, rename the outcome, Parquet output."""
    case = HERE / "heart_failure"
    src = case / "data" / "heart_failure_clinical_records.csv"
    cfg = init_config(case, src)
    cfg["fidelity"], cfg["seed"] = "joint", 3
    col(cfg, "DEATH_EVENT")["rename_to"] = "outcome"
    col(cfg, "time")["rename_to"] = "followup_days"
    run(case, src, cfg, "heart_failure.puppet.parquet")
    p = pd.read_parquet(case / "heart_failure.puppet.parquet")
    real = pd.read_csv(src)
    cfg2 = json.loads(json.dumps(cfg)); col(cfg2, "age")["action"] = "generalize"
    col(cfg2, "age")["params"]["n_bins"] = 5
    run_g = case / "generalized"; run_g.mkdir(exist_ok=True)
    (run_g / "config.json").write_text(json.dumps(cfg2, indent=2))
    (run_g / "log.txt").write_text(sh("make", str(src), "-c", str(run_g / "config.json"),
                                      "-o", str(run_g / "heart_failure.generalized.csv"), "--no-report"))
    g = pd.read_csv(run_g / "heart_failure.generalized.csv")
    checks(case, [
        f"age dtype in parquet puppet: {p['age'].dtype} (want integer, source has one stray 60.667)",
        f"columns renamed: {'outcome' in p and 'followup_days' in p and 'DEATH_EVENT' not in p}",
        f"time~death Spearman real {real.time.corr(real.DEATH_EVENT, method='spearman'):+.2f} "
        f"puppet {p.followup_days.corr(p.outcome, method='spearman'):+.2f}",
        f"generalized age bins: {sorted(g['age'].dropna().unique())}",
    ])


def penguins():
    """Marginals; pseudonymize a category (Island); keep species; 1000 rows (more than source); XLSX output."""
    case = HERE / "penguins"
    src = case / "data" / "penguins_raw.csv"
    cfg = init_config(case, src)
    cfg["fidelity"] = "marginals"
    col(cfg, "Island")["action"] = "pseudonymize"
    col(cfg, "Species")["action"] = "keep"
    run(case, src, cfg, "penguins.puppet.xlsx", "--rows", "1000")
    p = read_table(case / "penguins.puppet.xlsx")
    real = read_table(src)
    types = {c["name"]: c["type"] for c in cfg["columns"]}
    checks(case, [
        f"inferred types: {types}",
        f"rows: {len(p)} (asked 1000)",
        f"Species levels: {sorted(p['Species'].dropna().unique())}",
        f"Island pseudonyms: {sorted(p['Island'].dropna().unique())} (real: {sorted(real['Island'].dropna().unique())})",
        f"Date Egg sample: {list(p['Date Egg'].dropna()[:3])} (real format 2007-11-11)",
        f"Individual ID sample: {list(p['Individual ID'].dropna()[:5])} unique={p['Individual ID'].nunique()} "
        f"(real repeats individuals: {real['Individual ID'].nunique()} unique / {len(real)})",
        f"Comments levels: {p['Comments'].value_counts(dropna=False).head(4).to_dict()}",
        f"column names with spaces/parentheses kept: {list(p.columns) == list(real.columns)}",
    ])


PIMA_NAMES = ["pregnancies", "glucose", "blood_pressure", "skin_thickness", "insulin", "bmi",
              "diabetes_pedigree", "age", "outcome"]


def pima():
    """Shape fidelity; headerless file; zeros declared as missing; rename all columns; TSV output."""
    case = HERE / "pima"
    src = case / "data" / "pima-indians-diabetes.csv"
    cfg = init_config(case, src)
    cfg["fidelity"] = "shape"
    for c, name in zip(cfg["columns"], PIMA_NAMES):
        c["rename_to"] = name
    detected = {c["rename_to"]: c["params"].get("missing_values") for c in cfg["columns"] if c["params"].get("missing_values")}
    run(case, src, cfg, "pima.puppet.tsv")
    p = pd.read_csv(case / "pima.puppet.tsv", sep="\t")
    real = read_table(src)
    checks(case, [
        f"missing codes detected automatically: {detected} "
        f"(expected 0 for glucose, blood_pressure, skin_thickness, insulin, bmi; not pregnancies)",
        f"rows read: {len(real)} (file has 768 data rows, no header)",
        f"columns: {list(p.columns)}",
        f"insulin '0' (not measured) share: puppet {(p['insulin'] == 0).mean():.2f}, source {(real['column_5'] == '0').mean():.2f}; "
        f"blank cells in puppet: {int(p.isna().sum().sum())}",
        f"insulin when measured: real median {pd.to_numeric(real['column_5']).replace(0, np.nan).median():.0f}, "
        f"puppet median {p['insulin'].replace(0, np.nan).median():.0f} (shape level: uniform within the 1-99% range)",
        f"glucose min/max puppet {p['glucose'].min()}..{p['glucose'].max()}",
    ])


def breast_cancer():
    """Joint; headerless '.data' file; '?' missing; duplicate sample IDs pseudonymized consistently."""
    case = HERE / "breast_cancer"
    src = case / "data" / "breast-cancer-wisconsin.data"
    cfg = init_config(case, src)
    cfg["fidelity"] = "joint"
    col(cfg, "column_1")["rename_to"] = "sample_code"
    col(cfg, "column_1")["action"] = "pseudonymize"
    col(cfg, "column_11")["rename_to"] = "class"
    cfg["shuffle_real_columns"] = False  # keep duplicates on their rows to check consistency
    run(case, src, cfg, "breast_cancer.puppet.csv")
    p = pd.read_csv(case / "breast_cancer.puppet.csv", dtype=str)
    real = read_table(src)
    dup_real = real["column_1"].duplicated(keep=False)
    same = (pd.Series(real["column_1"].to_numpy()).groupby(p["sample_code"].to_numpy()).nunique() == 1).all()
    checks(case, [
        f"types: {[(c['name'], c['type'], c['action']) for c in cfg['columns']]}",
        f"'?' read as missing in column_7: {real['column_7'].isna().sum()} cells (expected 16)",
        f"duplicate real IDs: {int(dup_real.sum())} rows; duplicated fakes: {int(p['sample_code'].duplicated(keep=False).sum())}",
        f"each fake maps to exactly one real ID: {same}",
        f"class levels: {p['class'].value_counts().to_dict()}",
    ])


GSE_GROUPS = {"DG": "basal.virgin", "DH": "basal.virgin", "DI": "basal.pregnant", "DJ": "basal.pregnant",
              "DK": "basal.lactating", "DL": "basal.lactating", "LA": "luminal.virgin", "LB": "luminal.virgin",
              "LC": "luminal.pregnant", "LD": "luminal.pregnant", "LE": "luminal.lactating", "LF": "luminal.lactating"}


def gse60450():
    """Omics engine on a genes x samples count matrix (gzipped TSV in and out), default level,
    then a comparison of levels and sample groups (from the GEO sample sheet)."""
    from sockpuppet.config import PuppetConfig
    from sockpuppet.engine import make_puppet
    from sockpuppet.report import build_report

    case = HERE / "gse60450"
    src = case / "data" / "GSE60450_Lactation-GenewiseCounts.txt.gz"
    cfg = init_config(case, src)
    cfg["seed"] = 7
    real_cols = pd.read_csv(src, sep="\t", nrows=1).columns[2:]
    cfg["matrix"]["groups"] = {s: GSE_GROUPS[s[5:7]] for s in real_cols}  # sample sheet from GEO
    run(case, src, cfg, "gse60450.puppet.tsv.gz")
    p = pd.read_csv(case / "gse60450.puppet.tsv.gz", sep="\t")
    real = pd.read_csv(src, sep="\t")
    samples = real.columns[2:]
    psamples = [c for c in p.columns if c not in ("EntrezGeneID", "Length")]
    lines = [
        f"engine: {cfg['matrix']['engine']} ({cfg['matrix']['model']}), level {cfg['fidelity']} (12 samples < 30), "
        f"6 groups from the GEO sample sheet",
        f"shape {p.shape}; gene IDs and lengths kept in order: {(p['EntrezGeneID'] == real['EntrezGeneID']).all() and (p['Length'] == real['Length']).all()}",
        f"sample names pseudonymized: {psamples[:2]} ...",
        f"zero counts: real {(real[samples] == 0).mean().mean():.2f} puppet {(p[psamples] == 0).mean().mean():.2f}",
        f"library sizes real {real[samples].sum().min():,}..{real[samples].sum().max():,} "
        f"puppet {p[psamples].sum().min():,}..{p[psamples].sum().max():,}",
        "", "level / groups comparison (memorization on samples, 0.5 = none):",
    ]
    df = read_table(src)
    for label, fidelity, grouping in [("shape, no groups", "shape", None), ("shape, 6 groups", "shape", "all"),
                                      ("marginals, no groups", "marginals", None),
                                      ("marginals, 2 groups (cell type)", "marginals", "cell"),
                                      ("marginals, 6 groups (2 replicates)", "marginals", "all")]:
        c = PuppetConfig.from_dict(json.loads((case / "config.json").read_text()))
        c.fidelity = fidelity
        c.matrix["groups"] = {}
        if grouping:
            c.matrix["groups"] = {s: (GSE_GROUPS[s[5:7]] if grouping == "all" else GSE_GROUPS[s[5:7]].split(".")[0])
                                  for s in samples}
        r = make_puppet(df, c, b"k" * 32)
        rep = build_report(df, r.puppet, c, b"k" * 32)
        mem, f = rep["privacy"]["evaluation"]["memorization"], rep["fidelity"]
        lines.append(f"  {label:<36} memorization {mem['closer_to_train_share']:.2f} ({rep['privacy']['label']}); "
                     f"gene-by-gene r {f['gene_mean_correlation']:.2f}; distribution r {f['distribution_mean_correlation']:.2f}; "
                     f"sample corr {f['sample_correlation']['puppet']:.2f} (real {f['sample_correlation']['real']:.2f})"
                     + (f"; warning: {r.warnings[0][:60]}..." if r.warnings else ""))
    checks(case, lines)


CASES = {f.__name__: f for f in (heart_failure, penguins, pima, breast_cancer, gse60450)}

if __name__ == "__main__":
    for name in sys.argv[1:] or CASES:
        CASES[name]()
