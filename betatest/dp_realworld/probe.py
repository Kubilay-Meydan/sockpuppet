"""Probe DP on a real multi-table set: which person key is found, how each table is protected,
and whether any real identifier or rare value reaches the puppets."""
import sys, time, warnings
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from sockpuppet.datasets import load_many, make_bundle, shared_ids, person_key, key_columns
warnings.filterwarnings("ignore")

folder, names, eps = Path(sys.argv[1]), sys.argv[2].split(","), float(sys.argv[3])
files = [p for n in names for p in sorted(folder.glob(n))]
t0 = time.time()
ds = load_many(files)
keys = shared_ids(ds)
print(f"{len(ds)} tables, loaded in {time.time() - t0:.0f}s")
for k in keys:
    print(f"  key{' (people)' if k['person'] else ''}: " + ", ".join(f"{ds[i].name}.{c}" for i, c in key_columns(k).items()))
for d in ds:
    d.config.dp = {"epsilon": eps}
t0 = time.time()
made = make_bundle(ds, [], None, b"probe-key" * 4, keys)
print(f"made in {time.time() - t0:.0f}s")
for m in made:
    info = m.info["dp"]
    # real values of the same column (any real value of it, not other columns' number ranges)
    leaked = {c: int(m.puppet[c].dropna().astype(str).isin(set(m.dataset.df[c].dropna().astype(str))).sum())
              for c in m.puppet.columns if m.output_specs[c].type == "id" and c in m.dataset.df.columns}
    leaked = {c: n for c, n in leaked.items() if n}
    print(f"- {m.dataset.name}: {len(m.puppet)} rows, person: {info['unit_label'] or 'each row'}, "
          f"eps here {info['table_epsilon']:g} (tables {info['tables']}), units {info['units']}, report {m.report['privacy']['label']}"
          + (f", REAL IDS: {leaked}" if leaked else ""))
    for c in m.report["privacy"]["checks"]:
        if c["status"] != "good":
            print(f"    {c['status']}: {c['name']}: {c['detail'][:220]}")
    for w in m.warnings:
        if "too little" not in w and "too rare" not in w and "synthesized instead" not in w:
            print("    !", w[:200])
