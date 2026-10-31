"""Command line interface.

    sockpuppet inspect data.csv                 # inferred types and default actions
    sockpuppet init data.csv -o puppet.json     # write an editable config
    sockpuppet make data.csv -c puppet.json     # build the puppet
    sockpuppet reveal QX-00948                  # puppet ID -> real ID (local key)
    sockpuppet ui                               # local web interface
"""

from __future__ import annotations

import argparse
import json
import sys

import pandas as pd
from datetime import datetime
from pathlib import Path

from . import keystore
from .config import FIDELITY_LEVELS, ConfigError, PuppetConfig
from .engine import default_config, make_puppet
from .io import read_table, write_table


def _cmd_inspect(args) -> int:
    df = read_table(args.file)
    config, layout = default_config(df)
    print(f"{args.file}: {len(df)} rows x {len(df.columns)} columns")
    if layout["kind"] == "matrix":
        print(f"layout: matrix, features along {layout['features_axis']} ({layout['reason']})")
    else:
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
    return 0


def _cmd_init(args) -> int:
    df = read_table(args.file)
    config, _ = default_config(df, fidelity=args.fidelity, seed=args.seed)
    out = Path(args.output or Path(args.file).with_suffix("").name + ".puppet.json")
    config.save(out)
    print(f"wrote {out}. Edit actions and rename_to, then run: sockpuppet make {args.file} -c {out}")
    return 0


def _default_output(path: Path) -> Path:
    suffixes = "".join(path.suffixes)
    stem = path.name[: -len(suffixes)] if suffixes else path.name
    return path.with_name(f"{stem}.puppet{suffixes}")


def _cmd_make(args) -> int:
    src = Path(args.file)
    df = read_table(src)
    if args.config:
        config = PuppetConfig.load(args.config)
    else:
        config, _ = default_config(df)
    if args.fidelity:
        config.fidelity = args.fidelity
    if args.seed is not None:
        config.seed = args.seed
    if args.rows is not None:
        config.n_rows = args.rows

    out = Path(args.output) if args.output else _default_output(src)
    result = make_puppet(df, config, keystore.load_secret_key())
    write_table(result.puppet, out, result.output_specs)

    run_name = f"{out.name}-{datetime.now():%Y%m%d-%H%M%S}"
    mapping = {"source": str(src.resolve()), "puppet": str(out.resolve()), **result.mapping}
    run_dir = keystore.save_run(run_name, config.to_dict(), mapping)

    for w in result.warnings:
        print(f"warning: {w}", file=sys.stderr)
    print(f"wrote puppet {out} ({len(result.puppet)} rows, fidelity={config.fidelity}, seed={config.seed})")
    if args.report:
        from .report import build_report, render_html, summary_text

        report = build_report(df, result.puppet, config, keystore.load_secret_key())
        keystore.write_private(run_dir / "report.json", json.dumps(report, indent=1) + "\n")
        keystore.write_private(run_dir / "report.html", render_html(report, f"{src.name} \u2192 {out.name}"))
        print()
        print(summary_text(report))
        print(f"\nfull report: {run_dir / 'report.html'}")
    print(f"config, mapping and report saved privately in {run_dir} (do not share)")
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

    sp = sub.add_parser("inspect", help="show inferred column types and default actions")
    sp.add_argument("file")
    sp.set_defaults(func=_cmd_inspect)

    sp = sub.add_parser("init", help="write an editable JSON config for a table")
    sp.add_argument("file")
    sp.add_argument("-o", "--output", help="config path (default: <name>.puppet.json)")
    sp.add_argument("--fidelity", choices=FIDELITY_LEVELS, default="marginals")
    sp.add_argument("--seed", type=int, default=0)
    sp.set_defaults(func=_cmd_init)

    sp = sub.add_parser("make", help="build a puppet")
    sp.add_argument("file")
    sp.add_argument("-c", "--config", help="JSON config (default: inferred)")
    sp.add_argument("-o", "--output", help="puppet path; format follows the extension "
                                           "(default: <name>.puppet.<ext>)")
    sp.add_argument("--fidelity", choices=FIDELITY_LEVELS, help="override the config's fidelity")
    sp.add_argument("--seed", type=int, help="override the config's seed")
    sp.add_argument("--rows", type=int, help="number of puppet rows (default: same as source)")
    sp.add_argument("--no-report", dest="report", action="store_false",
                    help="skip the privacy and fidelity report")
    sp.set_defaults(func=_cmd_make)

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
    except (ConfigError, ValueError, NotImplementedError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
