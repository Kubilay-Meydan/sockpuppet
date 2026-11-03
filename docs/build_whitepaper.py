"""Build docs/sockpuppet-whitepaper.pdf.

Needs reportlab (not a Sock Puppet dependency):  pip install reportlab
Numbers come from whitepaper_data.json (made by running the beta tests and
benchmarks against the current code). Fonts: Georgia and Arial (macOS).

    python docs/build_whitepaper.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from reportlab.graphics.shapes import Circle, Drawing, Line, Polygon, Rect, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, CondPageBreak, Frame, KeepTogether, NextPageTemplate, PageBreak,
                                PageTemplate, Paragraph, Spacer, Table, TableStyle)

HERE = Path(__file__).resolve().parent
DATA = json.loads((HERE / "whitepaper_data.json").read_text())
OUT = HERE / "sockpuppet-whitepaper.pdf"

# --- fonts and tokens ----------------------------------------------------------
FONT_DIR = Path("/System/Library/Fonts/Supplemental")
for name, file in [("Serif", "Georgia.ttf"), ("Serif-Bold", "Georgia Bold.ttf"),
                   ("Serif-Italic", "Georgia Italic.ttf"), ("Serif-BoldItalic", "Georgia Bold Italic.ttf"),
                   ("Sans", "Arial.ttf"), ("Sans-Bold", "Arial Bold.ttf"),
                   ("Sans-Italic", "Arial Italic.ttf"), ("Sans-BoldItalic", "Arial Bold Italic.ttf")]:
    pdfmetrics.registerFont(TTFont(name, str(FONT_DIR / file)))
pdfmetrics.registerFontFamily("Serif", normal="Serif", bold="Serif-Bold", italic="Serif-Italic",
                              boldItalic="Serif-BoldItalic")
pdfmetrics.registerFontFamily("Sans", normal="Sans", bold="Sans-Bold", italic="Sans-Italic",
                              boldItalic="Sans-BoldItalic")

INK = colors.HexColor("#0b0b0b")
INK2 = colors.HexColor("#52514e")
MUTED = colors.HexColor("#898781")
RULE = colors.HexColor("#c3c2b7")
HAIR = colors.HexColor("#e1e0d9")
PANEL = colors.HexColor("#f4f3ef")
S1, S2, S3 = colors.HexColor("#2a78d6"), colors.HexColor("#eb6834"), colors.HexColor("#1baf7a")
GOOD, WARN, CRIT = colors.HexColor("#0ca30c"), colors.HexColor("#fab219"), colors.HexColor("#d03b3b")
TABLE_C, OMICS_C = colors.HexColor("#e8f0fb"), colors.HexColor("#fdeee6")  # branch tints (light S1 / S2)

PAGE_W, PAGE_H = A4
MARGIN = 22 * mm
TEXT_W = PAGE_W - 2 * MARGIN

body = ParagraphStyle("body", fontName="Serif", fontSize=9.6, leading=14.2, textColor=INK, spaceAfter=6.5)
lead = ParagraphStyle("lead", parent=body, fontSize=10.8, leading=16, textColor=INK)
small = ParagraphStyle("small", parent=body, fontSize=8.2, leading=11.4, textColor=INK2, spaceAfter=4)
caption = ParagraphStyle("caption", fontName="Sans", fontSize=7.9, leading=10.6, textColor=INK2, spaceBefore=3,
                         spaceAfter=12)
h1 = ParagraphStyle("h1", fontName="Sans-Bold", fontSize=15, leading=19, textColor=INK, spaceBefore=16, spaceAfter=7,
                    keepWithNext=1)
h2 = ParagraphStyle("h2", fontName="Sans-Bold", fontSize=11, leading=14, textColor=INK, spaceBefore=11, spaceAfter=4,
                    keepWithNext=1)
cell = ParagraphStyle("cell", fontName="Sans", fontSize=7.6, leading=9.8, textColor=INK)
cell_b = ParagraphStyle("cellb", parent=cell, fontName="Sans-Bold")
ref = ParagraphStyle("ref", parent=small, leftIndent=14, firstLineIndent=-14, spaceAfter=3)
bullet = ParagraphStyle("bullet", parent=body, leftIndent=11, firstLineIndent=-8, spaceAfter=3.5)


def P(text, style=body):
    return Paragraph(text, style)


def bullets(items):
    return [P(f"•&nbsp;&nbsp;{t}", bullet) for t in items]


def table(rows, widths, header=True, zebra=False):
    data = [[c if not isinstance(c, str) else P(c, cell_b if header and i == 0 else cell) for c in row]
            for i, row in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
    style = [("VALIGN", (0, 0), (-1, -1), "TOP"),
             ("LINEBELOW", (0, 0), (-1, 0), 0.8, INK) if header else ("LINEBELOW", (0, 0), (-1, 0), 0, colors.white),
             ("LINEBELOW", (0, 1), (-1, -1), 0.3, HAIR),
             ("TOPPADDING", (0, 0), (-1, -1), 3.2), ("BOTTOMPADDING", (0, 0), (-1, -1), 3.2),
             ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 5)]
    if zebra:
        style += [("BACKGROUND", (0, i), (-1, i), PANEL) for i in range(2, len(rows), 2)]
    t.setStyle(TableStyle(style))
    return t


# --- drawing helpers -----------------------------------------------------------

def wrap(text, font, size, width):
    lines, line = [], ""
    for word in text.split():
        trial = f"{line} {word}".strip()
        if pdfmetrics.stringWidth(trial, font, size) <= width or not line:
            line = trial
        else:
            lines.append(line)
            line = word
    if line:
        lines.append(line)
    return lines


def text_block(d, x, y_top, width, text, font="Sans", size=6.6, color=INK, leading=None):
    """Draw wrapped text starting at y_top (baseline of the first line ~ y_top - size); returns the bottom y."""
    leading = leading or size * 1.28
    y = y_top - size
    for paragraph in text.split("\n"):
        for line in wrap(paragraph, font, size, width):
            d.add(String(x, y, line, fontName=font, fontSize=size, fillColor=color))
            y -= leading
    return y + leading - size * 0.35


def box(d, x, y, w, h, fill=colors.white, stroke=RULE, r=3, sw=0.7):
    d.add(Rect(x, y, w, h, rx=r, ry=r, fillColor=fill, strokeColor=stroke, strokeWidth=sw))


def arrow(d, x1, y1, x2, y2, color=INK2, w=0.8):
    d.add(Line(x1, y1, x2, y2, strokeColor=color, strokeWidth=w))
    import math
    a = math.atan2(y2 - y1, x2 - x1)
    s = 4.2
    d.add(Polygon([x2, y2, x2 - s * math.cos(a - 0.42), y2 - s * math.sin(a - 0.42),
                   x2 - s * math.cos(a + 0.42), y2 - s * math.sin(a + 0.42)], fillColor=color, strokeColor=color,
                  strokeWidth=0.1))


def decision_label(d, x, y, text, fill=INK):
    """A small dark pill naming a decision ("Decision 3 · Action per column")."""
    w = pdfmetrics.stringWidth(text, "Sans-Bold", 7) + 12
    d.add(Rect(x, y, w, 12, rx=6, ry=6, fillColor=fill, strokeColor=fill))
    d.add(String(x + 6, y + 3.6, text, fontName="Sans-Bold", fontSize=7, fillColor=colors.white))
    return w


def option_rows(d, x, y_top, widths, rows, tint, name_font="Sans-Bold"):
    """Rows of [option | treatment | suggested for]; returns the bottom y."""
    y = y_top
    for name, treatment, suggested in rows:
        heights = []
        for text, wdt in zip((name, treatment, suggested), widths):
            heights.append(len(wrap(text, "Sans", 6.4, wdt - 7)) * 8.2 + 6)
        h = max(heights)
        box(d, x, y - h, sum(widths), h, fill=colors.white, stroke=HAIR, r=2)
        d.add(Rect(x, y - h, widths[0], h, fillColor=tint, strokeColor=HAIR, strokeWidth=0.7))
        cx = x
        for text, wdt, font, color in zip((name, treatment, suggested), widths, (name_font, "Sans", "Sans-Italic"),
                                          (INK, INK, INK2)):
            text_block(d, cx + 3.5, y - 3, wdt - 7, text, font=font, size=6.4, color=color, leading=8.2)
            cx += wdt
        y -= h + 2
    return y


# --- Figure 1: the decision graph ---------------------------------------------

def figure_decisions():
    """Drawn twice: once to measure where the branch contents end, then at the height that fits them."""
    _, bottom = _decisions(900)
    return _decisions(900 - (bottom - 74))[0]


def _decisions(H):
    W = TEXT_W
    d = Drawing(W, H)
    # Input and cleaning
    box(d, W / 2 - 150, H - 34, 300, 30, fill=PANEL)
    d.add(String(W / 2, H - 15, "Input table", fontName="Sans-Bold", fontSize=8.5, fillColor=INK, textAnchor="middle"))
    d.add(String(W / 2, H - 27, "CSV · TSV · TXT/.data (sniffed) · XLSX · Parquet · gzip · with or without header",
                 fontName="Sans", fontSize=6.6, fillColor=INK2, textAnchor="middle"))
    arrow(d, W / 2, H - 34, W / 2, H - 46)
    box(d, 0, H - 92, W, 46, fill=colors.white)
    decision_label(d, 6, H - 60, "Read & clean (every file)")
    text_block(d, 6, H - 64, W - 12,
               "Cells read as text (leading zeros, decimals and date formats preserved) · trimmed · NA, N/A, null, #N/A, ? read "
               "as missing · duplicate or blank headers renamed · a first row of numbers is data · missing-value codes "
               "detected per column: 0 cut off from the measurements, or sentinels (−9, 999…); modeled as missing, "
               "written back as the same code", size=6.6, color=INK2)
    # Layout decision
    arrow(d, W / 2, H - 92, W / 2, H - 104)
    lw = decision_label(d, W / 2 - 72, H - 118, "Decision 1 · Layout")
    split_y = H - 124
    left_w, gap = W * 0.6, 10
    right_x, right_w = left_w + gap, W - left_w - gap
    arrow(d, W / 2 - 72 + lw / 2, H - 118, left_w / 2, split_y - 8)
    arrow(d, W / 2 - 72 + lw / 2, H - 118, right_x + right_w / 2, split_y - 8)

    # Table branch
    top = split_y - 10
    box(d, 0, 66, left_w, top - 66, fill=TABLE_C, stroke=TABLE_C)
    d.add(String(6, top - 12, "TABLE", fontName="Sans-Bold", fontSize=8, fillColor=S1))
    d.add(String(36, top - 12, "rows are records (patients, visits); the default", fontName="Sans", fontSize=6.6,
                 fillColor=INK2))
    y = top - 22
    decision_label(d, 6, y - 12, "Decision 2 · Column type (inferred from a 20k-row sample)", fill=S1)
    y = text_block(d, 8, y - 16, left_w - 16,
                   "continuous · integer (≤1% stray decimals) · count · categorical (≤5 numeric levels, or "
                   "repeated strings) · date (format kept) · id (unique, ID-named with ≥50 values, or 5+ digit "
                   "codes) · text (long and mostly distinct) · gene_id · empty", size=6.4, color=INK)
    y -= 8
    decision_label(d, 6, y - 12, "Decision 3 · Action per column", fill=S1)
    widths = [52, left_w - 12 - 52 - 96, 96]
    y = option_rows(d, 6, y - 16, widths, [
        ("synthesize", "Drawn from a fitted model (Decision 4); no real value copied by design", "suggested: continuous, integer, count, categorical, date, text"),
        ("pseudonymize", "Format-preserving encryption: PT-00123 → QX-00948; consistent across tables; reversible only with the local key", "suggested: id; allowed: categorical, text, gene_id"),
        ("generalize", "Numbers → quantile bins with open outer bins (< 50, ≥ 70); dates → year or month", "suggested: integer, continuous, count, date"),
        ("keep", "Real values, shuffled independently per column so rows never re-form", "suggested: gene_id, empty; report flags others"),
        ("drop", "Removed from the puppet", "any type"),
    ], colors.HexColor("#d3e3f8"))
    y -= 6
    decision_label(d, 6, y - 12, "Decision 4 · Fidelity level (synthesized columns)", fill=S1)
    y = option_rows(d, 6, y - 16, widths, [
        ("shape", "Uniform within the 1st–99th percentile; uniform category levels; missing rates kept", "use: schema, types, formats only"),
        ("marginals", "Quantile function + kernel noise (log scale for counts and skewed values, none on scales ≤20 values); smoothed category frequencies; rare levels merged", "use: realistic columns, no relationships (default)"),
        ("joint", "As marginals, plus a Gaussian copula: correlations between numbers and categories and joint missingness; low-rank past 500 columns", "use: pipelines that must see real effects"),
    ], colors.HexColor("#d3e3f8"))
    table_bottom = y

    # Omics branch
    box(d, right_x, 66, right_w, top - 66, fill=OMICS_C, stroke=OMICS_C)
    d.add(String(right_x + 6, top - 12, "OMICS MATRIX", fontName="Sans-Bold", fontSize=8, fillColor=S2))
    text_block(d, right_x + 6, top - 15, right_w - 12,
               "genes × samples or samples × genes (gene IDs in a column or the headers, or 50+ numeric columns); "
               "the record to protect is the sample", size=6.4, color=INK2)
    y = top - 46
    rw = [44, right_w - 12 - 44]
    decision_label(d, right_x + 6, y - 12, "Decision 5 · Value model", fill=S2)
    y = option_rows(d, right_x + 6, y - 16, rw + [0.001], [
        ("counts", "Negative binomial per gene: mean per group, dispersion shrunk to the mean–dispersion trend; log-normal library sizes", ""),
        ("normalized", "Normal per gene: mean per group, sd shrunk to the trend", ""),
    ], colors.HexColor("#fbd9c8"))
    y -= 6
    decision_label(d, right_x + 6, y - 12, "Decision 6 · Level", fill=S2)
    y = option_rows(d, right_x + 6, y - 16, rw + [0.001], [
        ("shape", "Gene parameters shuffled across genes: real distributions and group effects, no gene follows the real samples. Default under 100 samples", ""),
        ("marginals", "Gene-specific parameters. 30+ samples, after the report", ""),
        ("joint", "Plus a factor model (rank 2) for gene–gene correlation. Many samples", ""),
    ], colors.HexColor("#fbd9c8"))
    y -= 6
    decision_label(d, right_x + 6, y - 12, "Option · Sample groups", fill=S2)
    right_bottom = text_block(d, right_x + 8, y - 16, right_w - 16,
                              "Condition per sample keeps group differences. Under 5 samples per group, gene-specific "
                              "group means identify the samples: use shape. Gene IDs and annotations kept; sample names "
                              "pseudonymized.", size=6.4, color=INK)
    left_bottom = table_bottom

    # Converge
    arrow(d, left_w / 2, 66, W / 2 - 40, 50)
    arrow(d, right_x + right_w / 2, 66, W / 2 + 40, 50)
    box(d, 0, 0, W, 48, fill=PANEL)
    d.add(String(8, 34, "Output", fontName="Sans-Bold", fontSize=8, fillColor=INK))
    text_block(d, 8, 30, W - 16,
               "Puppet in the output file's format, same column names (or renamed) and formats · report: holdout privacy test "
               "(memorization, exact and unique copies, attribute inference), configuration checks, fidelity · kept locally "
               "with owner-only permissions: secret key, run config, mapping, report", size=6.6, color=INK2)
    return d, min(left_bottom, right_bottom)


# --- Figure 2: type x action matrix -------------------------------------------

def figure_matrix():
    types = ["continuous", "integer", "count", "categorical", "date", "id", "text", "gene_id", "empty"]
    actions = ["synthesize", "pseudonymize", "generalize", "keep", "drop"]
    default = {"continuous": "synthesize", "integer": "synthesize", "count": "synthesize", "categorical": "synthesize",
               "date": "synthesize", "id": "pseudonymize", "text": "synthesize", "gene_id": "keep", "empty": "keep"}
    allowed = {t: {"keep", "synthesize", "drop"}
               | ({"generalize"} if t in ("continuous", "integer", "count", "date") else set())
               | ({"pseudonymize"} if t in ("id", "categorical", "text", "gene_id") else set()) for t in types}
    label_w, col_w, row_h = 78, (TEXT_W - 78) / len(actions), 15
    H = row_h * (len(types) + 1) + 26
    d = Drawing(TEXT_W, H)
    for j, a in enumerate(actions):
        d.add(String(label_w + col_w * (j + 0.5), H - 11, a, fontName="Sans-Bold", fontSize=7.4, fillColor=INK,
                     textAnchor="middle"))
    d.add(Line(0, H - 16, TEXT_W, H - 16, strokeColor=INK, strokeWidth=0.8))
    for i, t in enumerate(types):
        y = H - 16 - row_h * (i + 1)
        if i % 2 == 0:
            d.add(Rect(0, y, TEXT_W, row_h, fillColor=PANEL, strokeColor=None))
        d.add(String(4, y + 4.6, t, fontName="Sans", fontSize=7.4, fillColor=INK))
        for j, a in enumerate(actions):
            cx, cy = label_w + col_w * (j + 0.5), y + row_h / 2
            if default[t] == a:
                d.add(Circle(cx, cy, 4.2, fillColor=S1, strokeColor=S1))
            elif a in allowed[t]:
                d.add(Circle(cx, cy, 3.6, fillColor=colors.white, strokeColor=S1, strokeWidth=1.1))
            else:
                d.add(Line(cx - 3, cy, cx + 3, cy, strokeColor=MUTED, strokeWidth=0.8))
    y = 2
    d.add(Circle(6, y + 3, 3.6, fillColor=S1, strokeColor=S1))
    d.add(String(13, y + 0.6, "default for the type", fontName="Sans", fontSize=7, fillColor=INK2))
    d.add(Circle(100, y + 3, 3.2, fillColor=colors.white, strokeColor=S1, strokeWidth=1.1))
    d.add(String(107, y + 0.6, "available", fontName="Sans", fontSize=7, fillColor=INK2))
    d.add(Line(158, y + 3, 164, y + 3, strokeColor=MUTED, strokeWidth=0.8))
    d.add(String(169, y + 0.6, "not available (rejected when the config is validated)", fontName="Sans", fontSize=7,
                 fillColor=INK2))
    return d


# --- Figure 3: the fidelity dial ----------------------------------------------

def figure_dial():
    dial, real = DATA["dial"], DATA["dial_real_rel"]
    W = TEXT_W
    H = 168
    d = Drawing(W, H)
    left_w = W * 0.58
    # Panel A: relationships with death
    names = {"time": "follow-up time", "serum_creatinine": "serum creatinine", "ejection_fraction": "ejection fraction",
             "age": "age"}
    x0, x1 = 92, left_w - 8
    lo, hi = -0.65, 0.45
    sx = lambda v: x0 + (v - lo) / (hi - lo) * (x1 - x0)  # noqa: E731
    d.add(String(0, H - 10, "A  Correlation with death (Spearman)", fontName="Sans-Bold", fontSize=7.6, fillColor=INK))
    base_y = 30
    row_h = (H - 52 - base_y) / len(names)
    for v in (-0.6, -0.4, -0.2, 0, 0.2, 0.4):
        d.add(Line(sx(v), base_y - 4, sx(v), H - 34, strokeColor=HAIR if v else RULE, strokeWidth=0.5 if v else 0.8))
        d.add(String(sx(v), base_y - 13, f"{v:+.1f}" if v else "0", fontName="Sans", fontSize=6.4, fillColor=MUTED,
                     textAnchor="middle"))
    series = [("real", INK), ("shape", S1), ("marginals", S2), ("joint", S3)]
    for i, (key, label) in enumerate(names.items()):
        y = H - 40 - row_h * i - row_h / 2
        d.add(String(0, y - 2.4, label, fontName="Sans", fontSize=7, fillColor=INK))
        values = [real[key]] + [lvl["rel"][key] for lvl in dial]
        for k, ((name, color), v) in enumerate(zip(series, values)):
            yy = y + (1.5 - k) * 3.2
            if name == "real":
                d.add(Polygon([sx(v), yy + 4, sx(v) + 4, yy, sx(v), yy - 4, sx(v) - 4, yy], fillColor=INK,
                              strokeColor=colors.white, strokeWidth=0.8))
            else:
                d.add(Circle(sx(v), yy, 3.2, fillColor=color, strokeColor=colors.white, strokeWidth=0.8))
    lx = 92
    for name, color in series:
        if name == "real":
            d.add(Polygon([lx, H - 22, lx + 3.4, H - 25.4, lx, H - 28.8, lx - 3.4, H - 25.4], fillColor=INK, strokeColor=INK))
        else:
            d.add(Circle(lx, H - 25.4, 3, fillColor=color, strokeColor=color))
        d.add(String(lx + 6, H - 27.8, name, fontName="Sans", fontSize=6.8, fillColor=INK2))
        lx += 6 + pdfmetrics.stringWidth(name, "Sans", 6.8) + 14

    # Panel B: memorization and inference per level
    bx0 = left_w + 26
    bw = W - bx0
    d.add(String(left_w + 12, H - 10, "B  Privacy (5 splits; 0.5 = no memorization)", fontName="Sans-Bold", fontSize=7.6,
                 fillColor=INK))
    top, bottom = H - 34, 30
    sy = lambda v: bottom + v / 0.7 * (top - bottom)  # noqa: E731
    for v in (0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
        d.add(Line(bx0, sy(v), W, sy(v), strokeColor=HAIR if v not in (0, 0.5) else RULE,
                   strokeWidth=0.5 if v not in (0, 0.5) else 0.8))
        d.add(String(bx0 - 4, sy(v) - 2.2, f"{v:.1f}", fontName="Sans", fontSize=6.2, fillColor=MUTED, textAnchor="end"))
    group_w = bw / 3
    for i, lvl in enumerate(dial):
        gx = bx0 + group_w * i + group_w / 2
        for k, (key, color) in enumerate((("memorization", S1), ("inference", S2))):
            v = lvl[key]
            x = gx - 11 + k * 12
            d.add(Rect(x, sy(0), 10, sy(v) - sy(0), fillColor=color, strokeColor=None))
            d.add(String(x + 5, sy(v) + 2.5, f"{v:.2f}", fontName="Sans", fontSize=5.8, fillColor=INK2, textAnchor="middle"))
        d.add(String(gx, bottom - 11, lvl["level"], fontName="Sans", fontSize=6.8, fillColor=INK, textAnchor="middle"))
    d.add(Line(bx0, sy(0.5), W, sy(0.5), strokeColor=INK2, strokeWidth=0.8, strokeDashArray=None))
    lx = bx0
    for name, color in (("memorization share", S1), ("max inference risk", S2)):
        d.add(Rect(lx, H - 28, 8, 5, fillColor=color, strokeColor=None))
        d.add(String(lx + 11, H - 27.8, name, fontName="Sans", fontSize=6.8, fillColor=INK2))
        lx += 11 + pdfmetrics.stringWidth(name, "Sans", 6.8) + 12
    return d


# --- Figure 4: GSE60450 configurations ----------------------------------------

def gse_rows():
    rows = []
    pat = re.compile(r"^\s+(.+?)\s{2,}memorization ([\d.]+) \((.+?)\).*?sample corr ([\d.\-]+) \(real ([\d.]+)\)")
    for line in DATA["gse_checks"].splitlines():
        m = pat.match(line)
        if m:
            rows.append({"label": m.group(1), "memorization": float(m.group(2)), "verdict": m.group(3),
                         "corr": float(m.group(4)), "real_corr": float(m.group(5))})
    return rows


def figure_gse():
    rows = gse_rows()
    W, row_h = TEXT_W, 17
    H = row_h * len(rows) + 58
    d = Drawing(W, H)
    label_w, gap = 132, 40
    panel_w = (W - label_w - gap - 24) / 2
    ax = [label_w, label_w + panel_w + gap]
    d.add(String(ax[0], H - 10, "A  Memorization of samples (0.5 = none)", fontName="Sans-Bold", fontSize=7.6, fillColor=INK))
    d.add(String(ax[1], H - 10, "B  Mean sample–sample correlation", fontName="Sans-Bold", fontSize=7.6, fillColor=INK))
    top, bottom = H - 34, 26
    s = lambda k, v: ax[k] + v * panel_w  # noqa: E731
    color_of = {"low risk": GOOD, "review": WARN, "high risk": CRIT}
    for k in (0, 1):
        for v in (0, 0.25, 0.5, 0.75, 1.0):
            d.add(Line(s(k, v), bottom, s(k, v), top, strokeColor=HAIR, strokeWidth=0.5))
            d.add(String(s(k, v), bottom - 10, f"{v:g}", fontName="Sans", fontSize=6.2, fillColor=MUTED, textAnchor="middle"))
    real_corr = rows[0]["real_corr"] if rows else 0.47

    def label_x(k, v, ref):
        """After the bar, but past the reference line when the bar ends just short of it."""
        x = s(k, v) + 3
        return s(k, ref) + 4 if s(k, ref) - 20 < s(k, v) <= s(k, ref) + 1 else x

    for i, r in enumerate(rows):
        y = top - row_h * (i + 1) + 4
        d.add(String(0, y + 2, r["label"], fontName="Sans", fontSize=7, fillColor=INK))
        c = color_of.get(r["verdict"], MUTED)
        d.add(Rect(s(0, 0), y, s(0, r["memorization"]) - s(0, 0), 9, fillColor=c, strokeColor=None))
        d.add(String(label_x(0, r["memorization"], 0.5), y + 2, f"{r['memorization']:.2f}", fontName="Sans",
                     fontSize=6.2, fillColor=INK2))
        d.add(Rect(s(1, 0), y, s(1, r["corr"]) - s(1, 0), 9, fillColor=S1, strokeColor=None))
        d.add(String(label_x(1, r["corr"], real_corr), y + 2, f"{r['corr']:.2f}", fontName="Sans", fontSize=6.2,
                     fillColor=INK2))
    for k, v, label in ((0, 0.5, "0.5 = none"), (1, real_corr, f"real {real_corr:.2f}")):
        d.add(Line(s(k, v), bottom, s(k, v), top + 2, strokeColor=INK, strokeWidth=0.9))
        d.add(String(s(k, v), top + 5, label, fontName="Sans", fontSize=6.2, fillColor=INK, textAnchor="middle"))
    lx = 0
    for name, c in (("low risk", GOOD), ("review", WARN), ("high risk", CRIT)):
        d.add(Rect(lx, 2, 8, 6, fillColor=c, strokeColor=None))
        d.add(String(lx + 11, 2.6, name, fontName="Sans", fontSize=6.8, fillColor=INK2))
        lx += 11 + pdfmetrics.stringWidth(name, "Sans", 6.8) + 12
    d.add(String(lx + 10, 2.6, "Bars in A are colored by the report's verdict.", fontName="Sans", fontSize=6.8,
                 fillColor=INK2))
    return d


# --- page decoration -------------------------------------------------------------

def on_page(canvas, doc):
    canvas.saveState()
    canvas.setFont("Sans", 7)
    canvas.setFillColor(MUTED)
    canvas.drawString(MARGIN, 12 * mm, "Sock Puppet · whitepaper · v0.1 · October 2026")
    canvas.drawRightString(PAGE_W - MARGIN, 12 * mm, str(doc.page))
    canvas.setStrokeColor(HAIR)
    canvas.setLineWidth(0.5)
    canvas.line(MARGIN, 15 * mm, PAGE_W - MARGIN, 15 * mm)
    canvas.restoreState()


def on_cover(canvas, doc):
    canvas.saveState()
    canvas.setFillColor(S1)
    canvas.rect(0, PAGE_H - 9 * mm, PAGE_W, 9 * mm, stroke=0, fill=1)
    canvas.restoreState()


# --- content -------------------------------------------------------------------

def fmt(x, nd=2):
    return f"{x:.{nd}f}"


def build():
    beta, bench, dial = DATA["beta"], DATA["bench"], DATA["dial"]
    story = []
    cover_title = ParagraphStyle("t", fontName="Sans-Bold", fontSize=30, leading=34, textColor=INK, spaceAfter=10)
    cover_sub = ParagraphStyle("s", fontName="Serif-Italic", fontSize=14, leading=19, textColor=INK2, spaceAfter=26)
    meta = ParagraphStyle("m", fontName="Sans", fontSize=9, leading=13, textColor=INK2)
    story += [Spacer(1, 42 * mm), P("Sock Puppet", cover_title),
              P("Privacy-preserving stand-in tables for building analysis pipelines with AI assistants", cover_sub),
              P("Whitepaper · software version 0.1 · October 2026", meta),
              P("Kubilay Meydan", meta), Spacer(1, 16 * mm)]
    story.append(P(
        "<b>Abstract.</b> Analysts increasingly hand data tables to AI assistants to write cleaning, analysis and "
        "machine-learning pipelines. For clinical and omics data that is rarely acceptable: the table itself is the "
        "sensitive part. Sock Puppet replaces a table with a <i>puppet</i>: a file with the same schema, types, formats, "
        "missingness, identifier formats and category levels, whose values are synthetic. A pipeline written against "
        "the puppet runs unchanged on the real data. Every column passes through explicit decisions (type, action, "
        "fidelity level) and every puppet ships with a report that measures what it would reveal, by re-running the "
        "generator on half of the data and testing whether the result is closer to that half than to the other. "
        "Expression matrices use a dedicated engine that protects samples rather than genes. This paper describes the "
        "decisions and the treatment behind each option, the privacy measurement, and an evaluation on five public "
        "datasets from published studies, which surfaced 21 edge cases, including two that would have leaked real "
        "identifiers or individual samples.", lead))
    story += [NextPageTemplate("body"), PageBreak()]

    # 1
    story.append(P("1  The problem", h1))
    story.append(P(
        "An AI assistant asked to build a pipeline needs to know what the data looks like: column names and types, "
        "how missing values are written, value ranges, identifier formats, category levels, date formats, and roughly "
        "how columns relate. It does not need the patients. Yet the usual way to give it that knowledge is to paste or "
        "upload the table, or a sample of rows, which moves personal data to a third party."))
    story.append(P(
        "Synthetic data is the obvious substitute, with two caveats that shape the design. First, fidelity and "
        "privacy pull against each other: the closer synthetic records are to the original ones, the more they reveal, "
        "an effect reported by the authors of the Anonymeter framework [1] and in broader evaluations of synthetic data "
        "as anonymization [2]. Second, synthetic data is not private by default. A generator can memorize records, and "
        "aggregate statistics over many features can identify individuals even when no record is copied [3]."))
    story.append(P(
        "Sock Puppet therefore treats fidelity as a dial the user sets per task, and measures privacy for every "
        "puppet rather than assuming it. For pipeline development the structural level is often enough; the "
        "relationships level is there when a pipeline must reproduce real effects, at a measurable cost."))
    story.append(P("Design goals", h2))
    story += bullets([
        "<b>Same shape, fake contents.</b> Column names, types, formats (decimals, date formats, zero padding), "
        "missingness and missing-value codes match the source, so code written against the puppet runs on the real file.",
        "<b>Explicit decisions.</b> Every column gets a type and an action in an editable JSON config; nothing is "
        "hidden in a model.",
        "<b>Measured privacy.</b> A report with a traffic-light summary accompanies every puppet; secrets (key, "
        "mappings, report) stay on the user's machine.",
        "<b>Permissive and local.</b> MIT license, dependencies under BSD or Apache-2.0 (numpy, pandas, scipy, "
        "pyarrow), no network access, no telemetry.",
        "<b>Large tables.</b> Millions of rows and tens of thousands of columns on a laptop.",
    ])

    # 2
    story.append(P("2  Decisions and treatments", h1))
    story.append(P(
        "Figure 1 is the whole system as a sequence of decisions. Each file is read and cleaned the same way, then "
        "classified as an ordinary table or an omics matrix. Tables are configured per column (type, action) and "
        "per puppet (fidelity level). Matrices are configured per puppet (value model, level, sample groups). Figure 2 "
        "shows which actions each column type allows and which one Sock Puppet picks by default."))
    story.append(P("2.1  Reading and cleaning", h2))
    story.append(P(
        "Every cell is read as text, through Arrow's multi-threaded CSV reader, so inference sees values exactly as "
        "written: leading zeros in identifiers, the number of decimals, the date format. Cells are trimmed; NA, N/A, "
        "null, NaN, #N/A, None and ? become missing. Files without a header row (common in older repositories) are "
        "recognized when the first row contains only numbers; files with unknown extensions are read as delimited text "
        "when they are text; duplicate or blank column names are made unique."))
    story.append(P(
        "<b>Missing-value codes.</b> Many datasets write “missing” as a number. Two patterns are detected "
        "per numeric column. A pile of zeros cut off from the measurements (the smallest positive value is at least "
        "three times the typical spacing between values) marks 0 as “not measured”; genuine zero counts, "
        "spaced 0, 1, 2, do not qualify. Sentinels such as −9 in an otherwise non-negative column, or 999 far above "
        "every other value, are codes when they cover at least 0.5% of values. Codes are modeled as missing, so they "
        "do not distort the measurements, and written back as the same code in the puppet, so a pipeline built on it "
        "learns to handle them. On the Pima diabetes data [10] this finds exactly the five columns documented to use 0 "
        "for unmeasured values, and nothing in four other datasets."))

    story.append(KeepTogether([figure_decisions(), P(
        "<b>Figure 1.</b> Decisions taken for every puppet and the treatment behind each option. Left (blue): ordinary "
        "tables, where rows are records. Right (orange): omics matrices, where samples are the records to protect. "
        "“Suggested” lists the column types each option is meant for; Sock Puppet applies the defaults of "
        "Figure 2, and every choice can be changed in the config.", caption)]))
    story.append(KeepTogether([figure_matrix(), P(
        "<b>Figure 2.</b> Column types (rows) against actions (columns). Filled: the default Sock Puppet chooses after "
        "inference. Open: available. Gene identifiers are kept because they describe the genome rather than a person; "
        "kept columns of any other type are flagged in the report.", caption)]))

    story.append(P("2.2  Column types", h2))
    story.append(table([
        ["Type", "Recognized by", "Notes"],
        ["continuous", "numbers with a fractional part in more than 1% of values", "decimals recorded for output"],
        ["integer, count", "whole numbers (at most 1% stray decimals); count when non-negative with zeros",
         "a stray 60.667 among ages no longer makes the column a float"],
        ["categorical", "at most 5 distinct numbers, or strings that repeat (≤20 levels or <20% distinct)",
         "long repeated labels such as species names are categories, not text"],
        ["date", "one of ten formats parses ≥99% of values (day-first before month-first)", "format kept on output"],
        ["id", "unique strings or numbers; ID-like names with ≥50 distinct values even if repeated; 5+ digit codes",
         "repeated-measures IDs typed as categories would leak real IDs (Section 6)"],
        ["text", "long strings that are mostly distinct", "replaced by placeholder words of similar length"],
        ["gene_id", "Ensembl IDs, gene-named columns of symbols or Entrez numbers", "kept"],
        ["empty", "no values", "kept as empty"],
    ], [58, 220, TEXT_W - 278], zebra=True))
    story.append(Spacer(1, 6))
    story.append(P(
        "Types are inferred from a random sample of 20,000 rows; values that do not fit the type in the full table "
        "become missing, with a warning. All numeric columns are parsed with one Arrow cast and classified with "
        "vectorized statistics, so a 20,000-gene matrix is typed in seconds."))

    story.append(P("2.3  Actions", h2))
    story.append(P(
        "<b>Synthesize</b> draws values from a model of the column (Section 3). <b>Pseudonymize</b> replaces each "
        "value by a consistent fake of the same format (Section 4). <b>Generalize</b> coarsens real values: numbers "
        "into quantile bins whose outer bins are open-ended, so the real minimum and maximum are not revealed, and dates "
        "into years or months. <b>Keep</b> copies real values but shuffles each kept column independently, so kept "
        "columns never line up into real records; the report flags every kept column. <b>Drop</b> removes the column. "
        "Any column can be renamed; the mapping from puppet names to real names is stored locally for translating "
        "code back."))

    # 3
    story.append(P("3  Synthesis models", h1))
    story.append(P(
        "Each synthesized column is fitted once to a compact summary and then turns uniform random numbers into "
        "values. The same models serve all three fidelity levels: shape and marginals feed independent uniforms, joint "
        "feeds correlated ones from a copula. No model keeps the real rows."))
    story.append(table([
        ["Column", "Model", "Protections"],
        ["numbers, dates", "Quantile function on a grid of at most 2,001 points, plus Gaussian kernel noise (Silverman's "
         "bandwidth [14]). Counts and right-skewed values (skewness > 2) on a log1p scale, so noise is proportional to the "
         "value. No noise on discrete scales of 20 values or fewer.",
         "Trimmed to the 1st–99th percentile, so outliers (the one 103-year-old) never appear. Out-of-range noise is redrawn, "
         "not clipped onto the bounds."],
        ["categories", "Level frequencies with additive smoothing; numeric codes come back as numbers.",
         "Levels seen in fewer than 3 rows are merged into RARE_CATEGORY."],
        ["text", "Word-count distribution; placeholder sentences of matching length.", "No real words."],
        ["identifiers", "Fresh values in the real formats, unique by construction; each new ID is repeated as often as "
         "a real one was (repeated measures stay repeated).", "Unrelated to any real ID."],
        ["missingness", "Per-column rate; at joint level an indicator dimension per column in the copula.",
         "Missing-value codes written back as codes."],
    ], [60, 228, TEXT_W - 288], zebra=True))
    story.append(Spacer(1, 6))
    story.append(P("3.1  Joint fidelity: the Gaussian copula", h2))
    story.append(P(
        "At the joint level, each column's values are mapped to normal scores, their correlation matrix is estimated, "
        "and new correlated normals are drawn and turned back into values by each column's model. Three details "
        "matter in practice. Categories, and numeric values with many ties (a 1–10 score piled at 1), are scored "
        "at the conditional mean of the latent normal within their interval; scoring them at random within it adds "
        "noise and halved some correlations in testing. The resulting shrinkage is known exactly from the interval "
        "probabilities and divided out. Missingness gets its own indicator dimension, so whether a value is missing can "
        "depend on other columns without distorting the correlations between the values. Past 500 columns the "
        "correlation matrix is replaced by a factor model whose rank is capped at one factor per ten fitting rows; with "
        "rank close to the number of rows, factors span the individual rows and puppets become mixtures of them."))

    # 4
    story.append(P("4  Pseudonyms", h1))
    story.append(P(
        "Identifiers are pseudonymized by format-preserving encryption. A value is split into a template (which "
        "positions hold uppercase letters, lowercase letters or digits, and the literal characters around them) and "
        "its variable characters, which are encrypted with a keyed Feistel network over their mixed-radix value. The "
        "round function is SipHash-2-4 [5], vectorized in numpy and checked against the published test vector; each "
        "template has its own key derived from the secret key, and domains of up to 65,536 values use an explicit "
        "keyed permutation. The result keeps the format (PT-00123 becomes QX-00948, leading zeros and separators "
        "intact), is collision-free because it is a permutation, is consistent across tables without storing any list "
        "of real identifiers, and is reversible only with the local key. About a million identifiers are processed in "
        "three seconds on a laptop. Format-preserving encryption follows the FFX/FF1 design [6], with fewer rounds "
        "than a standardized cipher; it protects against readers of the puppet, not against someone holding the key."))

    # 5
    story.append(P("5  Omics matrices", h1))
    story.append(P(
        "An expression matrix breaks the table model in two ways. The record that needs protecting is the sample, not "
        "the gene; and there are tens of samples next to thousands of genes. Fitted to such data, the table engine's "
        "per-column distributions remember every sample: on a benchmark matrix of 60 training samples by 5,000 genes, "
        "73% of puppet samples were closer to the training samples than to unseen ones at the marginals level, and 97% "
        "at joint."))
    story.append(P(
        "The omics engine models samples with few parameters per gene, in the spirit of established count models "
        "[7, 8] and simulators [9]. Counts follow a negative binomial per gene, with a mean per sample group and a "
        "dispersion estimated by moments and shrunk towards the mean–dispersion trend (weight df/(df+10)); library "
        "sizes follow a log-normal fitted to the real ones. Normalized values follow a normal per gene with a shrunk "
        "standard deviation. Puppet sample <i>k</i> stands in for real sample <i>k</i>: it keeps that sample's group "
        "and a pseudonym of its name, so a puppet count matrix still joins with a pseudonymized metadata table, but its "
        "values are drawn from the model. Gene identifiers and annotations such as gene length are kept, in order."))
    story.append(P(
        "Even two parameters per gene identify samples when they are estimated from a handful of them, because "
        "small deviations summed over thousands of genes add up; this is the mechanism Homer et al. used to detect "
        "individuals from aggregate genotype frequencies [3]. Adding noise to the estimates, or coarsening group "
        "effects to whole log2 steps, did not remove the signal in testing. What does is the <b>shape</b> level: each "
        "gene receives another gene's fitted parameters. The distribution of expression, the mean–variance trend, "
        "zero fractions, library sizes and the size of group effects stay realistic, while no gene's values follow the "
        "real samples any more. Shape is the default under 100 samples; marginals keeps gene-specific parameters, and "
        "joint adds a factor model (rank 2) for gene–gene correlation."))

    # 6
    story.append(P("6  Measuring privacy", h1))
    story.append(P(
        "The report re-runs the puppet's configuration on half of a sample of the real rows (train) and compares the "
        "resulting puppet with that half and with the other half (holdout), which the generator never saw. A puppet "
        "that reveals its source looks more like its training rows than like unseen rows from the same population. "
        "Four checks follow."))
    story.append(table([
        ["Check", "Measure", "Flag (review / problem)"],
        ["Memorization", "Share of puppet rows closer to train than to holdout (distance to closest record); 0.5 = none",
         "excess > 0.05 and z > 2 / > 0.10 and z > 3"],
        ["Exact copies", "Puppet rows equal to a training row, against the rate at which holdout rows equal one by chance",
         "excess > 1% / > 5%"],
        ["Unique copies", "The same for one-of-a-kind training records (singling out)", "excess > 0.5% / > 2%"],
        ["Attribute inference", "Knowing all but one column of a person, guess the last from the nearest puppet row "
         "(numbers: within 5 percentile points). Risk = (success on train − success on holdout) / (1 − success on holdout), as in [1]",
         "lower bound > 0.05 / > 0.2"],
        ["Configuration", "Identifiers or other real values kept; rare categories passed through by keep or pseudonymize",
         "kept values / kept identifiers"],
    ], [72, 250, TEXT_W - 322], zebra=True))
    story.append(Spacer(1, 6))
    story.append(P(
        "Distances use an encoding where every column contributes at most 1: numbers as their position in the real "
        "distribution with a missing flag, categories one-hot. Two pitfalls were found and fixed during evaluation. "
        "First, fitting that encoding on the training half alone places training rows more evenly than unseen ones, "
        "so in high dimensions any smooth puppet looks closer to train: a control puppet that never saw the training "
        "data scored 0.73. Fitted on train and holdout pooled, it scores 0.48. Second, one random split is noisy on "
        "small tables (standard deviation 0.04 on 768 rows, about 1.5 times the binomial estimate), which raised a "
        "false alarm on a puppet that cannot memorize anything. The test now averages 5 splits up to 2,000 rows and 3 "
        "up to 10,000, and takes its uncertainty from the observed spread."))
    story.append(P(
        "For omics matrices the same test runs on samples: splits are stratified by group (otherwise a whole group in "
        "the training half looks like memorization), distances use log counts per million of the 2,000 most variable "
        "genes, and up to 30 splits are averaged because each split of a dozen samples is nearly all-or-nothing. Under "
        "20 samples the report states that the test has little power."))
    story.append(P(
        "The report also measures fidelity: per-column KS or total-variation distances, the change in pairwise "
        "associations (Spearman, Cramér's V, correlation ratio), and a PCA overlay; for matrices, gene means, the "
        "mean–variance trend, zero fractions, library sizes and a sample PCA. It summarizes the real data, so it is "
        "stored privately next to the key, never next to the puppet."))

    # 7
    story.append(P("7  Evaluation", h1))
    story.append(P("7.1  Five published datasets", h2))
    story.append(P(
        "Five public tables from published studies were run through Sock Puppet with a different combination of "
        "levels, actions and formats each, to find edge cases rather than to show the best case."))
    names = {"heart_failure": ("Heart failure [11, 12]", "299 × 13", "joint, renames, Parquet out"),
             "penguins": ("Palmer penguins [13]", "344 × 17", "marginals, pseudonymized category, one column kept, 1,000 rows, XLSX out"),
             "pima": ("Pima diabetes [10]", "768 × 9", "shape, no header, zero codes detected"),
             "breast_cancer": ("Breast cancer Wisconsin [15]", "699 × 11", "joint, .data file, ? as missing, duplicate sample codes"),
             "gse60450": ("Mouse mammary RNA-seq [16, 17]", "27,179 × 12", "omics, shape, six sample groups")}
    rows = [["Dataset", "Size", "Method", "Privacy", "Memorization", "Fidelity"]]
    for key, (name, size, method) in names.items():
        b = beta[key]
        rows.append([name, size, method, b["privacy"], fmt(b["memorization"]),
                     {"good": "faithful", "warning": "approximate", "critical": "rough"}[b["fidelity"]]
                     + f" ({fmt(b['similarity'])})"])
    story.append(table(rows, [92, 50, 150, 44, 64, TEXT_W - 400], zebra=True))
    story.append(P(
        "Memorization for GSE60450 is measured on samples. Heart failure is flagged for review: joint fidelity on "
        "about 150 training rows memorizes slightly (0.55 to 0.58 depending on the seed; 0.51 at marginals over 10 "
        "seeds). Penguins is flagged because a column was kept on purpose. Pima at shape level is approximate by design.",
        small))
    story.append(P(
        "The runs surfaced 21 edge cases, each fixed with a regression test. The two most serious would have leaked. "
        "Identifiers repeated across visits (each patient three times) were typed as a category; every ID appeared "
        "at least three times, so none was merged as rare, and synthesizing the column would have emitted real "
        "patient IDs. And with two replicates per group, the omics engine's group means were the samples themselves "
        "(memorization 1.00). Others concerned fidelity: zero-inflated counts lost their zeros (34% real, 1% puppet) "
        "until counts were smoothed on a log scale; kernel noise flattened a 1–10 score from 59% at 1 to 26% until "
        "discrete scales were left unsmoothed; random tie-breaking in the copula cut associations between ordinal "
        "scores to a third until ties were scored at their conditional means. The full list is in the repository's "
        "betatest folder."))
    story.append(CondPageBreak(80 * mm))
    story.append(P("7.2  The fidelity dial on a clinical table", h2))
    story.append(P(
        "On the heart failure data, follow-up time, serum creatinine and ejection fraction are associated with death, "
        "the relationships the original analyses model [11, 12]. Figure 3 shows what each level keeps."))
    story.append(KeepTogether([figure_dial(), P(
        f"<b>Figure 3.</b> Heart failure data (299 patients), seed 1. A: Spearman correlation of four variables with "
        f"death in the real data and in puppets at each level; only joint keeps them (follow-up time "
        f"{fmt(DATA['dial_real_rel']['time'])} real, {fmt(dial[2]['rel']['time'])} joint). B: memorization share "
        f"(0.5 = none) and highest attribute-inference risk. Column similarity: {fmt(dial[0]['similarity'])} shape, "
        f"{fmt(dial[1]['similarity'])} marginals, {fmt(dial[2]['similarity'])} joint.", caption)]))
    story.append(P(
        "Shape and marginals keep no relationship between columns; joint keeps all four within a few hundredths. "
        "The price shows in panel B: inference risk rises from about 3% to about 11% at joint, and memorization moves "
        "a little above 0.5. That is the trade-off described in Section 1, measured on one table."))
    story.append(CondPageBreak(70 * mm))
    story.append(P("7.3  Groups in a small expression study", h2))
    story.append(KeepTogether([figure_gse(), P(
        "<b>Figure 4.</b> GSE60450 (12 samples, six groups of two replicates) under five configurations. A: share of "
        "puppet samples closer to the samples the model was fitted on (30 stratified splits). B: mean correlation "
        "between samples, each matrix measured on its own 2,000 most variable genes; the real value is the vertical line.",
        caption)]))
    story.append(P(
        "Gene-specific parameters leak in a study this small, and more so with groups: marginals reaches 0.73 without "
        "groups and 1.00 with the six real groups. The shape level stays at or below chance, and with the six groups it "
        "also reproduces the sample structure (correlation 0.47, as in the real data). A pipeline developed on that "
        "puppet sees realistic counts, library sizes, zeros, mean–variance trend and group differences; it cannot "
        "recover what a particular gene does in these mice, which is exactly what must not leak."))
    story.append(P("7.4  Performance", h2))
    labels = {"tall200k.csv": "200,000 rows × 20 columns (joint)", "tall2m.csv": "2,000,000 rows × 20 columns, 2M unique IDs (joint)",
              "wide20k.csv": "120 samples × 20,000 genes (omics)"}
    story.append(table([["Table", "Puppet", "Puppet + report"]]
                       + [[labels[b["file"]], f"{b['no_report']:.0f} s", f"{b['with_report']:.0f} s"] for b in bench],
                       [300, 70, TEXT_W - 370]))
    story.append(P(
        f"Wall-clock time of the command-line tool from reading to writing, on a laptop under load (load average "
        f"{DATA['load']:.1f}). Before the optimizations of Section 2.2 and the block engine, 200,000 rows took 12 s and "
        "the 20,000-gene matrix about three minutes without a report.", small))
    story.append(P(
        "Speed comes from reading and writing through Arrow, inferring types on a sample, fitting and sampling "
        "numeric columns in two-dimensional blocks capped at 20 million cells (so memory stays bounded on tall "
        "tables), fitting the copula on at most 100,000 rows and sampling it in chunks, multi-threaded vectorized "
        "pseudonyms, and a report that works on samples (20,000 rows for the holdout test, 5,000 for fidelity). The "
        "whole table must fit in memory; as Arrow strings it takes roughly its CSV size."))

    # 8
    story.append(P("8  Limitations and next steps", h1))
    story += bullets([
        "<b>No formal guarantee.</b> The report measures specific attacks on held-out data; it does not bound all "
        "attacks. A differential-privacy mode for categorical tables is planned.",
        "<b>Small data.</b> Tables of a few hundred rows at joint level, and omics studies under about 100 samples at "
        "marginals level, show measurable memorization; the defaults and the report steer users away from them, but "
        "the tests have little statistical power there.",
        "<b>Relationships beyond pairs.</b> The Gaussian copula keeps monotone pairwise dependence, not interactions "
        "or multimodal structure. Sequential tree models [18] are a candidate for richer tables.",
        "<b>Constraints and multiple tables.</b> Logical constraints (a discharge after its admission, shares summing "
        "to 100%) and linked tables beyond shared pseudonyms are not modeled yet.",
        "<b>Un-puppet.</b> Mappings for renamed columns and pseudonyms are stored; a translator that rewrites a "
        "pipeline from puppet names to real ones is next.",
    ])

    story.append(P("References", h1))
    refs = [
        "Giomi M, Boenisch F, Wehmeyer C, Tasnádi B. A unified framework for quantifying privacy risk in synthetic "
        "data. <i>Proceedings on Privacy Enhancing Technologies</i> 2023;2023(2):312–328.",
        "Stadler T, Oprisanu B, Troncoso C. Synthetic data – anonymisation groundhog day. <i>31st USENIX Security "
        "Symposium</i>, 2022:1451–1468.",
        "Homer N, Szelinger S, Redman M, et al. Resolving individuals contributing trace amounts of DNA to highly "
        "complex mixtures using high-density SNP genotyping microarrays. <i>PLoS Genetics</i> 2008;4(8):e1000167.",
        "Patki N, Wedge R, Veeramachaneni K. The Synthetic Data Vault. <i>IEEE International Conference on Data "
        "Science and Advanced Analytics</i>, 2016:399–410.",
        "Aumasson J-P, Bernstein DJ. SipHash: a fast short-input PRF. <i>INDOCRYPT 2012</i>, LNCS 7668:489–508.",
        "Bellare M, Rogaway P, Spies T. The FFX mode of operation for format-preserving encryption. Submission to "
        "NIST, 2010; see also Dworkin M. NIST Special Publication 800-38G, 2016.",
        "Love MI, Huber W, Anders S. Moderated estimation of fold change and dispersion for RNA-seq data with DESeq2. "
        "<i>Genome Biology</i> 2014;15:550.",
        "Robinson MD, McCarthy DJ, Smyth GK. edgeR: a Bioconductor package for differential expression analysis of "
        "digital gene expression data. <i>Bioinformatics</i> 2010;26(1):139–140.",
        "Song D, Wang Q, Yan G, et al. scDesign3 generates realistic in silico data for multimodal single-cell and "
        "spatial omics. <i>Nature Biotechnology</i> 2024;42:247–252.",
        "Smith JW, Everhart JE, Dickson WC, Knowler WC, Johannes RS. Using the ADAP learning algorithm to forecast the "
        "onset of diabetes mellitus. <i>Proc Annu Symp Comput Appl Med Care</i> 1988:261–265.",
        "Ahmad T, Munir A, Bhatti SH, Aftab M, Raza MA. Survival analysis of heart failure patients: a case study. "
        "<i>PLOS ONE</i> 2017;12(7):e0181001.",
        "Chicco D, Jurman G. Machine learning can predict survival of patients with heart failure from serum "
        "creatinine and ejection fraction alone. <i>BMC Medical Informatics and Decision Making</i> 2020;20:16.",
        "Gorman KB, Williams TD, Fraser WR. Ecological sexual dimorphism and environmental variability within a "
        "community of Antarctic penguins (genus <i>Pygoscelis</i>). <i>PLOS ONE</i> 2014;9(3):e90081.",
        "Silverman BW. <i>Density Estimation for Statistics and Data Analysis</i>. Chapman and Hall, 1986.",
        "Wolberg WH, Mangasarian OL. Multisurface method of pattern separation for medical diagnosis applied to breast "
        "cytology. <i>PNAS</i> 1990;87(23):9193–9196.",
        "Fu NY, Rios AC, Pal B, et al. EGF-mediated induction of Mcl-1 at the switch to lactation is essential for "
        "alveolar cell survival. <i>Nature Cell Biology</i> 2015;17(4):365–375.",
        "Law CW, Alhamdoosh M, Su S, et al. RNA-seq analysis is easy as 1-2-3 with limma, Glimma and edgeR. "
        "<i>F1000Research</i> 2016;5:1408.",
        "Nowok B, Raab GM, Dibben C. synthpop: bespoke creation of synthetic data in R. <i>Journal of Statistical "
        "Software</i> 2016;74(11):1–26.",
    ]
    story += [P(f"[{i}]&nbsp;&nbsp;{r}", ref) for i, r in enumerate(refs, 1)]
    story.append(Spacer(1, 8))
    story.append(P(
        "Reference [4] is cited for context: the best-known Python synthetic data library is distributed under the "
        "Business Source License, one reason Sock Puppet implements its own models under MIT. Datasets [10]–[13], "
        "[15], [16] are public (UCI Machine Learning Repository, palmerpenguins, NCBI GEO GSE60450); group labels for "
        "GSE60450 follow [17]. Code, tests and the evaluation scripts are in the Sock Puppet repository.", small))
    return story


def main():
    doc = BaseDocTemplate(str(OUT), pagesize=A4, leftMargin=MARGIN, rightMargin=MARGIN, topMargin=20 * mm,
                          bottomMargin=22 * mm, title="Sock Puppet whitepaper", author="Kubilay Meydan",
                          subject="Privacy-preserving stand-in tables for AI-assisted pipeline development")
    frame = Frame(MARGIN, 22 * mm, TEXT_W, PAGE_H - 42 * mm, id="f", leftPadding=0, rightPadding=0, topPadding=0,
                  bottomPadding=0)
    doc.addPageTemplates([PageTemplate("cover", frames=[frame], onPage=on_cover),
                          PageTemplate("body", frames=[frame], onPage=on_page)])
    doc.build(build())
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
