"""Command line interface.

    sockpuppet inspect data.csv                 # what Sock Puppet sees: types, actions, matrix layout
    sockpuppet init data.csv -o puppet.json     # write an editable config
    sockpuppet make data.csv -c puppet.json     # build the puppet (same format, or --format)
    sockpuppet bundle meta.csv counts.h5ad      # several linked files -> one zip of puppets
    sockpuppet reveal QX-00948                  # puppet ID -> real ID (local key)
    sockpuppet ui                               # local web interface

Formats: CSV, TSV, TXT, MAF, Excel, Parquet, Feather, JSON lines; omics: GCT, GEO series
matrix, featureCounts, 10x Matrix Market and HDF5, AnnData (.h5ad), Loom, and per-sample
HTSeq / Salmon / kallisto / RSEM files (several merge into one matrix with `bundle`).
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

from . import keystore
from .config import FIDELITY_LEVELS, ConfigError, PuppetConfig
from .datasets import (Dataset, TABLE_OUTPUTS, as_table, default_output_name, detect_links, group_candidates, load,
                       load_many, make, make_bundle, output_formats, save, save_bundle)
from .io import UnsupportedData
from .omics_io import EXTENSIONS, LABELS, OmicsFormatError


def _inspect_table(ds: Dataset, path: str) -> None:
    df, config = ds.df, ds.config
    print(f"{path}: {len(df)} rows x {len(df.columns)} columns")
    print("layout: table")
    print()
    width = max([len(s.name) for s in config.columns] + [6])
    print(f"{'column':<{width}}  {'type':<12} {'action':<13} {'missing':>8} {'unique':>7}  missing codes")
    for spec in config.columns:
        s = df[spec.name]
        codes = spec.params.get("missing_values")
        coded = pd.to_numeric(s, errors="coerce").isin([float(c) for c in codes]).mean() if codes else 0.0
        note = f"{', '.join(codes)} ({coded:.1%})" if codes else ""
        print(f"{spec.name:<{width}}  {spec.type:<12} {spec.action:<13} "
              f"{s.isna().mean():>8.1%} {s.nunique():>7}  {note}")
    if any(spec.params.get("missing_values") for spec in config.columns):
        print("\nmissing codes: values detected as standing for \"missing\". They are modeled separately and "
              "written back as-is in the puppet. Remove them from params.missing_values if they are real values.")


def _inspect_omics(ds: Dataset, path: str) -> None:
    d, m = ds.data, ds.config.matrix
    fmt = LABELS.get(ds.source_format, ds.source_format.upper())
    print(f"{path}: omics matrix ({fmt}), {d.shape[0]:,} samples x {d.shape[1]:,} features"
          + (", sparse" if d.sparse else ""))
    if ds.layout.get("kind") == "matrix":
        print(f"layout: features along {ds.layout['features_axis']} ({ds.layout['reason']})")
    print(f"model: {m['model'].replace('_', ' ')}; level: {ds.config.fidelity}"
          + (" (default under 100 samples: gene parameters are shuffled across genes)" if ds.config.fidelity == "shape" else ""))
    print(f"features: {', '.join(d.features.columns)} (first rows: {', '.join(d.features['id'].astype(str).head(3))})")
    print(f"samples: {', '.join(d.samples[:4])}{' ...' if len(d.samples) > 4 else ''}")
    if d.sample_info is not None:
        print(f"sample table: {', '.join(d.sample_info.columns)}")
        if m.get("group_candidates"):
            print(f"possible groups (set matrix.group_column): {', '.join(m['group_candidates'])}")


def _cmd_inspect(args) -> int:
    ds = load(args.file)
    (_inspect_omics if ds.kind == "omics" else _inspect_table)(ds, args.file)
    print(f"\ncan be saved as: {', '.join(name for name, _ in output_formats(ds))}")
    return 0


def _cmd_init(args) -> int:
    ds = load(args.file)
    config = ds.config
    if args.fidelity:
        config.fidelity = args.fidelity
    config.seed = args.seed
    out = Path(args.output or Path(args.file).name.split(".")[0] + ".puppet.json")
    config.save(out)
    print(f"wrote {out}. Edit it, then run: sockpuppet make {args.file} -c {out}")
    return 0


def format_for(path: Path, ds: Dataset, explicit: str | None) -> str:
    """Output format: --format, else the output file's extension, else the source format."""
    allowed = [f for f, _ in output_formats(ds)]
    if explicit:
        if explicit not in allowed:
            raise ValueError(f"{ds.name} can't be saved as {explicit}; choose from {', '.join(allowed)}")
        return explicit
    name = path.name.lower()
    for fmt, suffix in sorted({**TABLE_OUTPUTS, **EXTENSIONS}.items(), key=lambda kv: -len(kv[1])):
        if name.endswith(suffix.lower()) and fmt in allowed:
            return fmt
    if name.endswith(".h5") and "10x_h5" in allowed:
        return "10x_h5"
    if name.endswith(".zip") and "mtx" in allowed:
        return "mtx"
    return allowed[0]


def _dp_settings(args, current: dict | None) -> dict | None:
    """--epsilon (and --delta, --unit) turn on differential privacy; without --epsilon the
    config's own setting stays."""
    if args.epsilon is None:
        return current
    out = {**(current or {}), "epsilon": args.epsilon}
    if args.delta is not None:
        out["delta"] = args.delta
    if args.unit:
        out["unit"] = None if args.unit.lower() == "none" else args.unit
    return out


def _add_dp_arguments(sp) -> None:
    g = sp.add_argument_group("differential privacy (tables only; Shape or Marginals level)")
    g.add_argument("--epsilon", type=float, help="privacy budget per person, e.g. 1 (strict) to 10 (loose); "
                   "turns differential privacy on")
    g.add_argument("--delta", type=float, help="chance the guarantee fails (default 1e-6)")
    g.add_argument("--unit", help="column naming the person, e.g. USUBJID: all their rows are protected together "
                   "(default: detected from names such as USUBJID, subject_id, PATIENT; 'none' for one row per person)")


def _print_dp(info: dict) -> None:
    d = info.get("dp")
    if d:
        who = f"each {d['unit_label']}" if d.get("unit_label") else "each row (no person column found; use --unit)"
        print(f"differential privacy: epsilon={d['epsilon']:g}, delta={d['delta']:g} for {who}"
              + (f" (shared by {d['tables'] - 1} tables and the ID pool: {d['table_epsilon']:g} here)"
                 if d["tables"] > 1 else ""))


def _apply_overrides(ds: Dataset, config: PuppetConfig, args) -> None:
    config.dp = _dp_settings(args, config.dp)
    if args.fidelity:
        config.fidelity = args.fidelity
    if args.seed is not None:
        config.seed = args.seed
    if args.rows is not None:
        if ds.kind == "omics":
            config.matrix["samples_out"] = args.rows
        else:
            config.n_rows = args.rows


def _cmd_make(args) -> int:
    src = Path(args.file)
    ds = load(src)
    if args.config:
        config = PuppetConfig.load(args.config)
        if ds.kind == "omics" and not config.matrix:
            ds = as_table(ds)  # a table config for a matrix file: treat it as a plain table
    else:
        config = ds.config
    _apply_overrides(ds, config, args)
    if ds.kind == "omics" and args.groups:
        config.matrix["group_column"] = args.groups
    key = keystore.load_secret_key()
    made = make(ds, config, key)
    out = Path(args.output) if args.output else src.with_name(default_output_name(ds, args.format or output_formats(ds)[0][0]))
    fmt = format_for(out, ds, args.format)
    save(made, out, fmt)

    run_name = f"{out.name}-{datetime.now():%Y%m%d-%H%M%S}"
    mapping = {"source": str(src.resolve()), "puppet": str(out.resolve()), **made.mapping}
    run_dir = keystore.save_run(run_name, config.to_dict(), mapping)
    for w in made.warnings:
        print(f"warning: {w}", file=sys.stderr)
    size = (f"{len(made.puppet)} rows" if ds.kind == "table"
            else f"{made.puppet.shape[0]:,} samples x {made.puppet.shape[1]:,} features")
    print(f"wrote puppet {out} ({size}, {LABELS.get(fmt, fmt)}, fidelity={config.fidelity}, seed={config.seed})")
    _print_dp(made.info)
    if args.report:
        from .report import render_html, summary_text

        keystore.write_private(run_dir / "report.json", json.dumps(made.report, indent=1, default=str) + "\n")
        keystore.write_private(run_dir / "report.html", render_html(made.report, f"{src.name} → {out.name}"))
        print()
        print(summary_text(made.report))
        print(f"\nfull report: {run_dir / 'report.html'}")
    print(f"config, mapping and report saved privately in {run_dir} (do not share)")
    return 0


def _cmd_bundle(args) -> int:
    paths = [Path(p) for p in args.files]
    datasets = load_many(paths)
    links = detect_links(datasets)
    for ds in datasets:
        if args.fidelity:
            ds.config.fidelity = args.fidelity
        ds.config.seed = args.seed
        if ds.kind == "table":
            ds.config.dp = _dp_settings(args, ds.config.dp)
    print(f"{len(datasets)} datasets:")
    for ds in datasets:
        print(f"  {ds.name}: {ds.kind}, {ds.rows:,} x {ds.cols:,}, level {ds.config.fidelity}")
    for link in links:
        omics, table = datasets[link["omics"]], datasets[link["table"]]
        print(f"linked: {omics.name} samples <-> {table.name}.{link['column']} ({link['matched']}/{link['samples']} matched)")
        if args.groups and args.groups not in table.df.columns:
            raise ValueError(f"{table.name} has no column {args.groups}; "
                             f"candidates: {', '.join(group_candidates(datasets, link))}")
    key = keystore.load_secret_key()
    made = make_bundle(datasets, links, args.groups, key)
    for m in made:
        print(f"  {m.dataset.name}: privacy {m.report['privacy']['label']}")
        if m.info.get("dp"):
            d = m.info["dp"]
            print(f"    differential privacy: epsilon {d['table_epsilon']:g} of {d['epsilon']:g} "
                  + (f"per {d['unit_label']}" if d.get("unit_label") else "per row (no link to a person column)"))
        for w in m.warnings:
            print(f"    warning: {w}", file=sys.stderr)
    out = Path(args.output or "bundle.puppet.zip")
    save_bundle(made, out)
    run_dir = keystore.save_run(f"{out.name}-{datetime.now():%Y%m%d-%H%M%S}",
                                {"datasets": [{"name": d.name, "config": d.config.to_dict()} for d in datasets]},
                                {"links": [{k: v for k, v in link.items() if k != "rows"} for link in links]})
    from .report import render_html

    for i, m in enumerate(made):
        keystore.write_private(run_dir / f"report-{i + 1}.html", render_html(m.report, m.dataset.name))
    print(f"wrote {out}; reports saved privately in {run_dir}")
    return 0


def _cmd_reveal(args) -> int:
    from .pseudonym import Pseudonymizer

    for real in Pseudonymizer(keystore.load_secret_key(), args.namespace).reveal_many(args.values):
        print(real)
    return 0


def _cmd_ui(args) -> int:
    from .ui.server import serve

    serve(port=args.port, open_browser=not args.no_browser)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="sockpuppet", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    sp = sub.add_parser("inspect", help="show what Sock Puppet sees in a file")
    sp.add_argument("file")
    sp.set_defaults(func=_cmd_inspect)

    sp = sub.add_parser("init", help="write an editable JSON config for a file")
    sp.add_argument("file")
    sp.add_argument("-o", "--output", help="config path (default: <name>.puppet.json)")
    sp.add_argument("--fidelity", choices=FIDELITY_LEVELS)
    sp.add_argument("--seed", type=int, default=0)
    sp.set_defaults(func=_cmd_init)

    sp = sub.add_parser("make", help="build a puppet")
    sp.add_argument("file")
    sp.add_argument("-c", "--config", help="JSON config (default: inferred)")
    sp.add_argument("-o", "--output", help="puppet path (default: <name>.puppet.<ext>)")
    sp.add_argument("--format", help="output format (default: from --output's extension, else the source format)")
    sp.add_argument("--fidelity", choices=FIDELITY_LEVELS, help="override the config's fidelity")
    sp.add_argument("--seed", type=int, help="override the config's seed")
    sp.add_argument("--rows", type=int, help="puppet rows (tables) or samples (matrices); default: same as source")
    sp.add_argument("--groups", help="omics: sample-table column to use as sample groups")
    sp.add_argument("--no-report", dest="report", action="store_false", help="skip the privacy and fidelity report")
    _add_dp_arguments(sp)
    sp.set_defaults(func=_cmd_make)

    sp = sub.add_parser("bundle", help="several linked files (e.g. metadata + matrices) -> one zip of puppets")
    sp.add_argument("files", nargs="+", help="files, folders' archives, or per-sample quantification files")
    sp.add_argument("-o", "--output", help="zip path (default: bundle.puppet.zip)")
    sp.add_argument("--groups", help="metadata column whose values become the sample groups of linked matrices")
    sp.add_argument("--fidelity", choices=FIDELITY_LEVELS)
    sp.add_argument("--seed", type=int, default=0)
    _add_dp_arguments(sp)
    sp.set_defaults(func=_cmd_bundle)

    sp = sub.add_parser("ui", help="open the local web interface (127.0.0.1 only)")
    sp.add_argument("--port", type=int, default=8765)
    sp.add_argument("--no-browser", action="store_true", help="don't open a browser tab")
    sp.set_defaults(func=_cmd_ui)

    sp = sub.add_parser("reveal", help="turn pseudonymized values back into real ones (needs the local key)")
    sp.add_argument("values", nargs="+")
    sp.add_argument("--namespace", default="", help="the column's pseudonym namespace, if set")
    sp.set_defaults(func=_cmd_reveal)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (ConfigError, ValueError, NotImplementedError, FileNotFoundError, UnsupportedData, OmicsFormatError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
