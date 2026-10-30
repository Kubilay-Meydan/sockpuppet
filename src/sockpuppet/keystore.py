"""Local secrets: the pseudonymization key and per-run mapping files.

Everything here stays on this machine (default ~/.sockpuppet, override with
SOCKPUPPET_HOME) and must never be shipped alongside a puppet.
"""

from __future__ import annotations

import json
import os
import secrets
from pathlib import Path


def home() -> Path:
    return Path(os.environ.get("SOCKPUPPET_HOME") or Path.home() / ".sockpuppet")


def _private_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    os.chmod(path, 0o700)
    return path


def write_private(path: Path, text: str) -> None:
    _private_dir(path.parent)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(text)


def load_secret_key(base: Path | None = None) -> bytes:
    """The pseudonymization key, created on first use."""
    path = (base or home()) / "secret.key"
    if not path.exists():
        write_private(path, secrets.token_hex(32) + "\n")
    return bytes.fromhex(path.read_text().strip())


def save_run(run_name: str, config: dict, mapping: dict, base: Path | None = None) -> Path:
    """Store a run's config and un-puppet mapping; returns the run directory."""
    run_dir = _private_dir((base or home()) / "runs" / run_name)
    write_private(run_dir / "config.json", json.dumps(config, indent=2, ensure_ascii=False) + "\n")
    write_private(run_dir / "mapping.json", json.dumps(mapping, indent=2, ensure_ascii=False) + "\n")
    return run_dir
