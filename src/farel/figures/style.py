"""Figure styles and reproducible export (M8, ADR-016 D8).

Two styles share the Okabe-Ito colour-blind-safe palette, the ICML column widths and the
deterministic export (PDF without timestamps, embedded TrueType/Type 42 fonts; 300-dpi
PNG):

* ``development``: sans-serif, small type, figure titles and explanatory notes drawn in the
  figure (review);
* ``publication``: Times-compatible serif (STIXGeneral, bundled with matplotlib, so identical
  on every platform), 8 pt labels and at least 7 pt for every other text (ticks, legends,
  numerical annotations, status line) at the final printed size, lines >= 0.5 pt, no
  overall figure titles or notes (captions and provenance go to the manifest and the PDF
  metadata); panel labels kept. Every figure fits the ICML text area (6.75 x 9 in) with at
  least 1 in left for its caption (``MAX_WIDTH`` x ``MAX_HEIGHT``); ``audit`` checks size,
  type size, clipping, overlapping text and text contrast.

Both always show the status line (e.g. pilot) and, when applicable, a watermark (partial
experiment, synthetic example). The same data, style and matplotlib version give
byte-identical files.
"""

from __future__ import annotations

import re
import textwrap
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.text import Text

STYLE_VERSION = 4  # 3: frozen, grid-snapped layout; 4: text-area fit, >= 7 pt, audit
ONE_COLUMN, TWO_COLUMNS = 3.25, 6.75  # inches (ICML)
TEXT_AREA = (6.75, 9.0)  # ICML text area, inches
CAPTION_ALLOWANCE = 1.0  # inches kept free for the caption
MAX_WIDTH, MAX_HEIGHT = TEXT_AREA[0], TEXT_AREA[1] - CAPTION_ALLOWANCE
MIN_FONT_PT = 7.0  # publication: every essential text at the final printed size
MIN_CONTRAST = 4.5  # WCAG AA for normal-size text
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
    "development": {**_BASE, "font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
                    "font.size": 7,
                    "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5,
                    "ytick.labelsize": 6.5, "legend.fontsize": 6.5},
    "publication": {**_BASE, "font.family": "serif", "font.serif": ["STIXGeneral"],
                    "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8,
                    "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                    "legend.fontsize": 7},
}
# explicit text sizes by role (points at the final printed size)
SIZES = {
    "development": {"annot": 5.5, "small": 4.8, "legend": 6.0, "status": 4.8, "cell": 4.2,
                    "panel": 6.5, "tick": 6.0},
    "publication": {"annot": 7.0, "small": 7.0, "legend": 7.0, "status": 7.0, "cell": 7.0,
                    "panel": 8.0, "tick": 7.0},
}
TEXT_DARK = "#333333"  # secondary text (contrast 12.6:1 on white)
PDF_METADATA = {"CreationDate": None, "ModDate": None, "Creator": "farel"}
PNG_METADATA = {"Software": "farel"}
_STATE = {"mode": "development"}


def set_mode(mode: str) -> None:
    if mode not in MODES:
        raise ValueError(f"unknown figure style {mode!r}")
    _STATE["mode"] = mode


def mode() -> str:
    return _STATE["mode"]


def fs(role: str) -> float:
    """Explicit text size for a role (annot, small, legend, status, cell, panel, tick)."""
    return SIZES[mode()][role]


def figure(width: float, height: float) -> plt.Figure:
    """A figure of the final printed size (inches)."""
    plt.rcParams.update(RC[mode()])
    return plt.figure(figsize=(width, height), layout="constrained")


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
    """Status line (and, in the development style, the note) in a bottom band; watermark.

    The development style adds the band to the figure height, so the plotting area is the
    same in both styles; the publication band is part of the figure's final size."""
    w, h = fig.get_size_inches()
    width = max(40, int(w * 25))
    raw = getattr(fig, "farel_note", "") if mode() == "development" else ""
    text = "\n".join(textwrap.fill(line, width) for line in raw.split("\n") if line)
    n_note = text.count("\n") + 1 if text else 0
    if mode() == "development":
        band_in = 0.12 + n_note * 0.1 + (0.06 if text else 0)  # inches
        fig.set_size_inches(w, h + band_in)
        h += band_in
    else:
        band_in = 0.16
    band = band_in / h
    fig.get_layout_engine().set(rect=(0, band, 1, 1 - band))  # (left, bottom, w, h)
    if text:
        fig.text(0.01, band - 0.03 / h, text, ha="left", va="top", fontsize=5.2,
                 color="#333333")
    if status:
        fig.text(0.995, 0.02 / h, status, ha="right", va="bottom", fontsize=fs("status"),
                 color="#555555")
    if watermark:
        wm = fig.text(0.5, 0.5, watermark, ha="center", va="center", fontsize=26,
                      color="#D55E00", alpha=0.16, rotation=25)
        wm.farel_watermark = True


LAYOUT_GRID = 1e-4  # figure fraction (0.2 px at 300 dpi on a 6.75 in figure)


def freeze_layout(fig: plt.Figure) -> None:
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
    supers = [(t, t.get_position()) for t in (fig._suptitle, fig._supxlabel, fig._supylabel)
              if t is not None]
    fig.set_layout_engine("none")
    for ax, pos in positions:
        ax.set_position([snap(pos.x0), snap(pos.y0), snap(pos.width), snap(pos.height)])
    for t, pos in supers:
        t.set_position((snap(pos[0]), snap(pos[1])))


def save(fig: plt.Figure, base: Path, subject: str = "") -> list[Path]:
    """``base``.pdf and ``base``.png, deterministic; provenance in the PDF metadata."""
    pdf, png = base.parent / f"{base.name}.pdf", base.parent / f"{base.name}.png"
    meta = dict(PDF_METADATA)
    if subject:
        meta["Subject"] = subject
    freeze_layout(fig)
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


# --------------------------------------------------------------------------- audit


def _luminance(color: Any) -> float:
    r, g, b = (c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
               for c in to_rgb(color))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(fg: Any, bg: Any) -> float:
    """WCAG contrast ratio of two colours (1 to 21)."""
    a, b = sorted((_luminance(fg), _luminance(bg)), reverse=True)
    return (a + 0.05) / (b + 0.05)


def text_color_on(bg: Any) -> str:
    """Black or white, whichever contrasts more with ``bg`` (always >= 4.58:1)."""
    return "black" if contrast("black", bg) >= contrast("white", bg) else "white"


def audit(fig: plt.Figure) -> dict[str, Any]:
    """Layout audit of a figure after layout: size, smallest type, texts outside the figure,
    overlapping texts and text contrast (against white, or the cell colour recorded in
    ``farel_bg`` for annotations drawn on coloured cells). The watermark is ignored."""
    drawn: list[Text] = []
    original = Text.draw

    def record(self: Text, renderer: Any) -> None:
        drawn.append(self)
        original(self, renderer)

    Text.draw = record  # capture the texts actually drawn (ticks in view, etc.)
    try:
        fig.canvas.draw()
    finally:
        Text.draw = original
    renderer = fig.canvas.get_renderer()
    W, H = fig.bbox.width, fig.bbox.height
    texts, boxes = [], []
    for t in dict.fromkeys(drawn):
        if (not t.get_visible() or not t.get_text().strip()
                or getattr(t, "farel_watermark", False)):
            continue
        bb = t.get_window_extent(renderer)
        if bb.width <= 0 or bb.height <= 0:
            continue
        texts.append(t)
        boxes.append((bb.x0, bb.y0, bb.x1, bb.y1))
    small = sorted({round(float(t.get_fontsize()), 2) for t in texts
                    if t.get_fontsize() < MIN_FONT_PT - 1e-9})
    tol = 0.5
    clipped = [t.get_text() for t, (x0, y0, x1, y1) in zip(texts, boxes, strict=True)
               if x0 < -tol or y0 < -tol or x1 > W + tol or y1 > H + tol]
    b = np.array(boxes) if boxes else np.zeros((0, 4))
    overlaps = []
    if len(b):
        ix = np.minimum(b[:, None, 2], b[None, :, 2]) - np.maximum(b[:, None, 0], b[None, :, 0])
        iy = np.minimum(b[:, None, 3], b[None, :, 3]) - np.maximum(b[:, None, 1], b[None, :, 1])
        hit = (ix > 1.0) & (iy > 1.0)  # more than 1 px in both directions
        for i, j in zip(*np.nonzero(np.triu(hit, 1)), strict=True):
            overlaps.append((texts[i].get_text(), texts[j].get_text()))
    low = []
    for t in texts:
        bg = to_rgb(getattr(t, "farel_bg", "white"))
        a = 1.0 if t.get_alpha() is None else float(t.get_alpha())
        fg = tuple(a * f + (1 - a) * g for f, g in zip(to_rgb(t.get_color()), bg, strict=True))
        if contrast(fg, bg) < MIN_CONTRAST:
            low.append(t.get_text())
    w_in, h_in = fig.get_size_inches()
    return {"width_in": round(float(w_in), 3), "height_in": round(float(h_in), 3),
            "fits_text_area": bool(w_in <= MAX_WIDTH + 1e-9 and h_in <= MAX_HEIGHT + 1e-9),
            "min_font_pt": round(min((float(t.get_fontsize()) for t in texts), default=0), 2),
            "small_text_pt": small, "clipped": clipped, "overlapping": overlaps,
            "low_contrast": low}
