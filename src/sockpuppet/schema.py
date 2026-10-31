"""Make a table from a description, with no real data ("Create table" in the UI).

Each column is {"name", "type", "spec", "missing"}; `spec` is a short text whose
meaning depends on the type:

    integer, count   "18-90"                      uniform whole numbers in the range
    continuous       "18.5-35.0"                  uniform, decimals as written
    categorical      "asthma, copd, healthy"      levels, equally likely
    date             "2020-01-01..2024-12-31"     uniform days, format as written
    id               "PT-00000"                   unique IDs: 0 = digit, X/x = letter
    text             "3-12"                       placeholder sentences, words per row
    empty            (ignored)

`missing` is the share of missing cells (0-1).
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .infer import DATE_FORMATS
from .models import LOREM

TYPES = ("integer", "count", "continuous", "categorical", "date", "id", "text", "empty")
EXAMPLES = {
    "integer": "18-90", "count": "0-10", "continuous": "18.5-35.0", "categorical": "asthma, copd, healthy",
    "date": "2020-01-01..2024-12-31", "id": "PT-00000", "text": "3-12", "empty": "",
}


class SchemaError(ValueError):
    pass


def _range(spec: str, name: str) -> tuple[str, str]:
    m = re.fullmatch(r"\s*(-?[\d.]+)\s*(?:-|\.\.|to)\s*(-?[\d.]+)\s*", spec or "")
    if not m:
        raise SchemaError(f"{name}: write a range like 18-90")
    return m.group(1), m.group(2)


def _date_format(text: str) -> str:
    for fmt in DATE_FORMATS:
        try:
            pd.to_datetime(text, format=fmt)
            return fmt
        except ValueError:
            continue
    raise SchemaError(f"unrecognized date {text!r}; write 2020-01-01 or 01.01.2020")


def _column(col: dict, n: int, rng: np.random.Generator) -> list:
    name, kind, spec = col.get("name") or "column", col.get("type", "integer"), str(col.get("spec") or "")
    if kind not in TYPES:
        raise SchemaError(f"{name}: unknown type {kind!r}")
    if kind in ("integer", "count"):
        lo, hi = (int(float(v)) for v in _range(spec or EXAMPLES[kind], name))
        if hi < lo:
            lo, hi = hi, lo
        return [str(v) for v in rng.integers(lo, hi + 1, n)]
    if kind == "continuous":
        a, b = _range(spec or EXAMPLES[kind], name)
        decimals = max(len(a.split(".")[1]) if "." in a else 0, len(b.split(".")[1]) if "." in b else 0)
        lo, hi = sorted((float(a), float(b)))
        return [f"{v:.{decimals}f}" for v in rng.uniform(lo, hi, n)]
    if kind == "categorical":
        levels = [v.strip() for v in (spec or EXAMPLES[kind]).split(",") if v.strip()]
        if not levels:
            raise SchemaError(f"{name}: list the categories, separated by commas")
        return list(rng.choice(levels, n))
    if kind == "date":
        parts = re.split(r"\s*(?:\.\.|\bto\b)\s*", spec or EXAMPLES[kind])
        if len(parts) != 2:
            raise SchemaError(f"{name}: write a date range like 2020-01-01..2024-12-31")
        fmt = _date_format(parts[0])
        start, end = sorted(pd.to_datetime(p, format=_date_format(p)) for p in parts)
        days = rng.integers(0, (end - start).days + 1, n)
        return list((start + pd.to_timedelta(days, unit="D")).strftime(fmt))
    if kind == "id":
        return _ids_from_pattern(spec or EXAMPLES[kind], n, rng, name)
    if kind == "text":
        lo, hi = (int(float(v)) for v in _range(spec or EXAMPLES[kind], name))
        out = []
        for k in rng.integers(max(lo, 1), max(hi, lo, 1) + 1, n):
            sentence = " ".join(rng.choice(LOREM, k))
            out.append(sentence[0].upper() + sentence[1:])
        return out
    return [None] * n


def _ids_from_pattern(pattern: str, n: int, rng: np.random.Generator, name: str) -> list[str]:
    """Unique IDs from a pattern: 0 = digit, X = uppercase letter, x = lowercase letter,
    anything else kept as typed (so "PT-00000" gives PT-48291, PT-00317, ...)."""
    slots = [(i, ch) for i, ch in enumerate(pattern) if ch in "0Xx"]
    if not slots:
        raise SchemaError(f"{name}: an ID pattern needs digits (0) or letters (X), e.g. PT-00000")
    space = np.prod([10.0 if ch == "0" else 26.0 for _, ch in slots])
    if space < n:
        raise SchemaError(f"{name}: {pattern} allows only {int(space):,} different IDs; add 0s or Xs")
    out: list[str] = []
    seen: set[str] = set()
    while len(out) < n:
        k = n - len(out)
        cells = np.empty((k, len(pattern)), dtype=object)
        for i, ch in enumerate(pattern):
            if ch == "0":
                cells[:, i] = rng.integers(0, 10, k).astype(str)
            elif ch in "Xx":
                base = 65 if ch == "X" else 97
                cells[:, i] = [chr(base + v) for v in rng.integers(0, 26, k)]
            else:
                cells[:, i] = ch
        for value in ("".join(row) for row in cells):
            if value not in seen:
                seen.add(value)
                out.append(value)
    return out


def generate_from_schema(columns: list[dict], n_rows: int, seed: int = 0) -> pd.DataFrame:
    if not columns:
        raise SchemaError("add at least one column")
    if not 1 <= n_rows <= 5_000_000:
        raise SchemaError("rows must be between 1 and 5,000,000")
    names = [c.get("name") or f"column_{i + 1}" for i, c in enumerate(columns)]
    if len(set(names)) != len(names):
        raise SchemaError("column names must be unique")
    rng = np.random.default_rng(seed)
    out = {}
    for name, col in zip(names, columns):
        values = pd.Series(_column({**col, "name": name}, n_rows, rng), dtype=object)
        share = float(col.get("missing") or 0)
        if not 0 <= share <= 1:
            raise SchemaError(f"{name}: missing must be between 0 and 1")
        values[rng.random(n_rows) < share] = None
        out[name] = values
    return pd.DataFrame(out).astype(pd.StringDtype("pyarrow"))
