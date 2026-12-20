"""Figure style and reproducible export (M8, ADR-016 D8).

Okabe-Ito colour-blind-safe palette; embedded TrueType (Type 42) fonts; ICML column
widths; PDF without timestamps and 300-dpi PNG. The same data, style and matplotlib
version give byte-identical files.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

STYLE_VERSION = 1
ONE_COLUMN, TWO_COLUMNS = 3.25, 6.75  # inches (ICML)
OKABE_ITO = {"black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73",
             "yellow": "#F0E442", "blue": "#0072B2", "vermillion": "#D55E00",
             "purple": "#CC79A7"}
CLASS_COLORS = {0: OKABE_ITO["blue"], 1: OKABE_ITO["vermillion"]}
SERIES = [OKABE_ITO[k] for k in ("blue", "vermillion", "green", "orange", "purple", "sky",
                                 "black", "yellow")]
RC = {
    "font.family": "DejaVu Sans", "font.size": 7, "axes.titlesize": 7.5,
    "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "legend.fontsize": 6.5, "legend.frameon": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "lines.linewidth": 1.0,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
    "ps.fonttype": 42, "svg.hashsalt": "farel", "savefig.dpi": 300, "figure.dpi": 100,
    "path.simplify": False,
}
PDF_METADATA = {"CreationDate": None, "ModDate": None, "Creator": "farel"}
PNG_METADATA = {"Software": "farel"}


def figure(width: float, height: float) -> plt.Figure:
    plt.rcParams.update(RC)
    return plt.figure(figsize=(width, height), layout="constrained")


def stamp(fig: plt.Figure, text: str, partial: bool) -> None:
    """Reserve a bottom band for the figure's note (``fig.farel_note``) and the status
    line (pilot / provenance); for partial analyses, add a watermark."""
    import textwrap

    width = max(40, int(fig.get_figwidth() * 25))  # characters at 5.2 pt
    note = "\n".join(textwrap.fill(line, width) for line in
                     getattr(fig, "farel_note", "").split("\n") if line)
    lines = 1 + (note.count("\n") + 1 if note else 0)
    band = min(0.3, lines * 0.11 / fig.get_figheight())
    fig.get_layout_engine().set(rect=(0, band, 1, 1 - band))  # (left, bottom, w, h)
    if note:
        fig.text(0.01, band - 0.01, note, ha="left", va="top", fontsize=5.2, color="#333333")
    fig.text(0.995, 0.004, text, ha="right", va="bottom", fontsize=4.8, color="#555555")
    if partial:
        fig.text(0.5, 0.5, "PARTIAL EXPERIMENT", ha="center", va="center", fontsize=28,
                 color="#D55E00", alpha=0.18, rotation=25)


def save(fig: plt.Figure, base: Path) -> list[Path]:
    """``base``.pdf and ``base``.png, deterministic."""
    pdf, png = base.with_suffix(".pdf"), base.with_suffix(".png")
    fig.savefig(pdf, format="pdf", metadata=PDF_METADATA)
    fig.savefig(png, format="png", dpi=300, metadata=PNG_METADATA)
    plt.close(fig)
    return [pdf, png]
