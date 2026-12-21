"""Figure styles and reproducible export (M8, ADR-016 D8).

Two styles share the Okabe-Ito colour-blind-safe palette, the ICML column widths and the
deterministic export (PDF without timestamps, embedded TrueType/Type 42 fonts; 300-dpi
PNG):

* ``development``: sans-serif, small type, figure titles and explanatory notes drawn in the
  figure (review);
* ``publication``: Times-compatible serif (STIXGeneral, bundled with matplotlib, so identical
  on every platform), 8.5 pt labels and 7.5 pt ticks and legends, lines >= 0.5 pt, no
  overall figure titles or notes (captions and provenance go to the manifest and the PDF
  metadata); panel labels kept.

Both always show the status line (e.g. pilot) and, when applicable, a watermark (partial
experiment, synthetic example). The same data, style and matplotlib version give
byte-identical files.
"""

from __future__ import annotations

import re
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

STYLE_VERSION = 3  # 3: frozen, grid-snapped layout at export
ONE_COLUMN, TWO_COLUMNS = 3.25, 6.75  # inches (ICML)
OKABE_ITO = {"black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73",
             "yellow": "#F0E442", "blue": "#0072B2", "vermillion": "#D55E00",
             "purple": "#CC79A7"}
CLASS_COLORS = {0: OKABE_ITO["blue"], 1: OKABE_ITO["vermillion"]}
MODEL_STYLE = {"mlp": {"marker": "o", "color": OKABE_ITO["blue"], "filled": True},
               "logistic": {"marker": "s", "color": OKABE_ITO["vermillion"], "filled": False}}
SERIES = [OKABE_ITO[k] for k in ("blue", "vermillion", "green", "orange", "purple", "sky",
                                 "black", "yellow")]
NEUTRAL = "#8C8C8C"
MODES = ("development", "publication")
_BASE = {
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "lines.linewidth": 1.0, "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.hashsalt": "farel", "savefig.dpi": 300,
    "figure.dpi": 100, "path.simplify": False, "legend.frameon": False,
}
RC = {
    "development": {**_BASE, "font.family": "DejaVu Sans", "font.size": 7,
                    "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5,
                    "ytick.labelsize": 6.5, "legend.fontsize": 6.5},
    "publication": {**_BASE, "font.family": "serif", "font.serif": ["STIXGeneral"],
                    "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8.5,
                    "axes.labelsize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                    "legend.fontsize": 7.5},
}
FONT_SCALE = {"development": 1.0, "publication": 1.4}  # explicit small text (annotations)
HEIGHT_SCALE = {"development": 1.0, "publication": 1.15}
PDF_METADATA = {"CreationDate": None, "ModDate": None, "Creator": "farel"}
PNG_METADATA = {"Software": "farel"}
_STATE = {"mode": "development"}


def set_mode(mode: str) -> None:
    if mode not in MODES:
        raise ValueError(f"unknown figure style {mode!r}")
    _STATE["mode"] = mode


def mode() -> str:
    return _STATE["mode"]


def fs(size: float) -> float:
    """Explicit font size, scaled for the current style."""
    return round(size * FONT_SCALE[mode()], 2)


def figure(width: float, height: float) -> plt.Figure:
    plt.rcParams.update(RC[mode()])
    return plt.figure(figsize=(width, height * HEIGHT_SCALE[mode()]), layout="constrained")


def fig_title(fig: plt.Figure, text: str) -> None:
    """Overall figure title: development style only."""
    fig.farel_title = text
    if mode() == "development":
        fig.suptitle(text, x=0.01, ha="left", fontsize=7.5)


def axis_title(ax: plt.Axes, text: str, panel: bool = True, **kw) -> None:
    """Panel labels are kept in every style; a single-axis figure's title (``panel=False``)
    only in the development style."""
    fig = ax.figure
    if not panel:
        fig.farel_title = text
    if panel or mode() == "development":
        ax.set_title(text, loc="left", **kw)


def note(fig: plt.Figure, text: str) -> None:
    """Explanatory note: drawn in the development style; always kept as the caption."""
    fig.farel_note = text


def stamp(fig: plt.Figure, status: str, watermark: str | None = None) -> None:
    """Reserve a bottom band for the note (development) and the status line; watermark."""
    width = max(40, int(fig.get_figwidth() * 25))
    raw = getattr(fig, "farel_note", "") if mode() == "development" else ""
    text = "\n".join(textwrap.fill(line, width) for line in raw.split("\n") if line)
    n_note = text.count("\n") + 1 if text else 0
    band_in = 0.12 + n_note * 0.1 + (0.04 if text else 0)  # inches
    band = min(0.35, band_in / fig.get_figheight())
    fig.get_layout_engine().set(rect=(0, band, 1, 1 - band))  # (left, bottom, w, h)
    if text:
        fig.text(0.01, band - 0.012, text, ha="left", va="top", fontsize=5.2, color="#333333")
    if status:
        fig.text(0.995, 0.004, status, ha="right", va="bottom", fontsize=fs(4.8),
                 color="#555555")
    if watermark:
        fig.text(0.5, 0.5, watermark, ha="center", va="center", fontsize=26,
                 color="#D55E00", alpha=0.16, rotation=25)


LAYOUT_GRID = 1e-4  # figure fraction (0.2 px at 300 dpi on a 6.75 in figure)


def _freeze_layout(fig: plt.Figure) -> None:
    """Run constrained layout once, snap every axes (and the suptitle) to a fixed grid and
    freeze the layout.

    The constrained-layout solver (kiwisolver) can return positions that differ in the last
    bits between processes (memory-address-dependent ordering), which was observed as rare
    byte differences between otherwise identical exports. Snapping to ``LAYOUT_GRID`` removes
    that noise; exports then depend only on the figure.
    """
    if fig.get_layout_engine() is None:
        return
    fig.draw_without_rendering()

    def snap(v: float) -> float:
        return round(round(v / LAYOUT_GRID) * LAYOUT_GRID, 6)

    positions = [(ax, ax.get_position()) for ax in fig.axes]
    title = fig._suptitle.get_position() if fig._suptitle is not None else None
    fig.set_layout_engine("none")
    for ax, pos in positions:
        ax.set_position([snap(pos.x0), snap(pos.y0), snap(pos.width), snap(pos.height)])
    if title is not None:
        fig._suptitle.set_position((snap(title[0]), snap(title[1])))


def save(fig: plt.Figure, base: Path, subject: str = "") -> list[Path]:
    """``base``.pdf and ``base``.png, deterministic; provenance in the PDF metadata."""
    pdf, png = base.parent / f"{base.name}.pdf", base.parent / f"{base.name}.png"
    meta = dict(PDF_METADATA)
    if subject:
        meta["Subject"] = subject
    _freeze_layout(fig)
    fig.savefig(pdf, format="pdf", metadata=meta)
    fig.savefig(png, format="png", dpi=300, metadata=PNG_METADATA)
    plt.close(fig)
    return [pdf, png]


def pdf_fonts(path: Path) -> list[dict[str, object]]:
    """Fonts of a matplotlib PDF (a pdffonts substitute): name, subtype, embedded.

    Matplotlib writes font dictionaries uncompressed; a font is embedded when its
    descriptor references a font file (FontFile, FontFile2 or FontFile3).
    """
    data = Path(path).read_bytes().decode("latin-1")
    objs = dict(re.findall(r"(\d+) 0 obj\s*(<<.*?>>)\s*(?:stream|endobj)", data, re.S))
    out = []
    for body in objs.values():
        if "/Type /Font" not in body or "/Subtype" not in body:
            continue
        sub = re.search(r"/Subtype /(\w+)", body).group(1)
        if sub == "Type0":
            continue  # its descendant CIDFont is listed
        name = re.search(r"/BaseFont /([^\s/>]+)", body)
        desc = re.search(r"/FontDescriptor (\d+) 0 R", body)
        embedded = bool(desc and re.search(r"/FontFile[23]? \d+ 0 R",
                                           objs.get(desc.group(1), "")))
        out.append({"name": name.group(1) if name else "", "subtype": sub,
                    "embedded": embedded})
    return out
