"""The author's figure fingerprint: one palette, one type scale, one set of glyphs and helpers for every paper.

Extracted from spectral-security/scripts/p1_paper_figures.py (ICML 2027), the reference look. Import it in a
paper's figure script, call setup() with the venue, and draw with the helpers:

    import sys; sys.path.insert(0, "path/to/research-writing/scripts")
    import fingerprint as fp
    FULL, COL = fp.setup("iclr")            # widths in inches: ICLR single column 5.5; ICML 6.75 and 3.25
    fig = plt.figure(figsize=(FULL, 2.2)); ax = fp.axes_in(fig, 0.9, 0.35, 2.0, 1.6)
    ax.scatter(x, y, **fp.EFFECT); fp.interval(ax, y0, lo, hi, fp.ORANGE); fp.save(fig, out_path)

Semantics, the same in every paper (a reader who has seen one figure reads the next):
  ORANGE (#E69F00) the effect or the method's own value; ORANGE_DARK (#B35900) the headline number printed on
  Figure 1 and emphasised text; BLUE (#0072B2) an intervention, a fix or a reference structure; GREEN (#009E73)
  a third series only when needed; open white circles (CTRL) the unablated / baseline / control value; grey
  (BAND, NULL) random controls and nulls; INK (#1A1A1A) text, axes and differences. A mean is a short vertical
  tick in INK; an interval is a thin horizontal line in the series colour.
Type: LaTeX serif (newtx) at 7 pt, panel headings 8 pt with a bold "(a)"; axes 0.5 pt; no top or right spine;
light x grid only on dot plots. Every number on a figure comes from the paper's macros or result files.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

INK, GREY, BAND, GRID = "#1A1A1A", "#9E9E9E", "#D9D9D9", "#EBEBEB"
ORANGE, ORANGE_DARK, BLUE, GREEN, MID, MUTED = "#E69F00", "#B35900", "#0072B2", "#009E73", "#7F7F7F", "#8C8C8C"
WIDTHS = {"iclr": (5.5, 5.5), "icml": (6.75, 3.25), "neurips": (5.5, 5.5)}

# glyphs (scatter keyword sets; s is the marker area in pt^2)
CTRL = dict(marker="o", s=13, facecolor="white", edgecolor=INK, linewidths=0.6)       # baseline / control
EFFECT = dict(marker="o", s=14, facecolor=ORANGE, edgecolor=INK, linewidths=0.4)      # the effect, the method
FIX = dict(marker="s", s=11, facecolor=BLUE, edgecolor=BLUE, linewidths=0.4)           # intervention / reference
DIFF = dict(marker="o", s=13, facecolor=INK, edgecolor=INK, linewidths=0.4)            # a paired difference
NULL = dict(marker="o", s=11, facecolor="white", edgecolor=MID, linewidths=0.6)       # a null draw
NULL_ALT = dict(marker="^", s=12, facecolor="white", edgecolor=MID, linewidths=0.6)   # a second null


def setup(venue="iclr"):
    """Apply the type scale and return (full width, column width) in inches for the venue."""
    plt.rcParams.update({
        "pgf.texsystem": "pdflatex", "pgf.rcfonts": False, "text.usetex": True,
        "pgf.preamble": r"\usepackage[T1]{fontenc}\usepackage{amsmath}\usepackage{newtxtext}\usepackage{newtxmath}",
        "text.latex.preamble": r"\usepackage[T1]{fontenc}\usepackage{amsmath}\usepackage{newtxtext}\usepackage{newtxmath}",
        "font.family": "serif", "font.size": 7, "axes.titlesize": 8, "axes.labelsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.linewidth": 0.5,
        "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2.2, "ytick.major.size": 2.2,
        "xtick.major.pad": 1.8, "ytick.major.pad": 1.8, "axes.labelpad": 2.0,
        "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
        "savefig.bbox": None, "lines.linewidth": 1.0, "axes.titlepad": 3.0,
    })
    return WIDTHS[venue]


def axes_in(fig, left, bottom, width, height):
    """Axes placed in inches from the lower left corner of the figure."""
    W, H = fig.get_size_inches()
    return fig.add_axes([left / W, bottom / H, width / W, height / H])


def text_in(fig, x, y, s, **kw):
    W, H = fig.get_size_inches()
    return fig.text(x / W, y / H, s, **kw)


def heading(fig, x, y, letter, s=""):
    """Panel heading at its top left: bold letter, then the quantity, 8 pt."""
    lab = (rf"\textbf{{({letter})}} " if letter else "") + s
    return text_in(fig, x, y, lab, fontsize=8, ha="left", va="baseline")


def legend_row(fig, x, y, items, **kw):
    """One row of glyphs and labels, no frame, 7 pt; items are (handle, label)."""
    W, H = fig.get_size_inches()
    opts = dict(loc="lower left", bbox_to_anchor=(x / W, y / H), ncol=len(items), frameon=False, fontsize=7,
                handlelength=0.9, handletextpad=0.35, columnspacing=1.1, borderaxespad=0, borderpad=0)
    opts.update(kw)
    return fig.legend([h for h, _ in items], [lab for _, lab in items], **opts)


def glyph(style, **kw):
    """A legend handle drawn with a scatter style."""
    g = dict(ls="none", marker=style["marker"], ms=np.sqrt(style.get("s", 12)), mfc=style["facecolor"],
             mec=style["edgecolor"], mew=style["linewidths"])
    g.update(kw)
    return Line2D([], [], **g)


def mean_tick():
    return Line2D([], [], ls="none", marker="|", ms=4.5, mew=1.4, color=INK)


def dot_axes(ax, ys, labels):
    """A dot-plot axis: one row per label, no y spine, light x grid. ys: {key: y}; labels: {key: text}."""
    ax.set_yticks(list(ys.values()))
    ax.set_yticklabels([labels[k] for k in ys])
    ax.tick_params(axis="y", length=0, pad=3)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(min(ys.values()) - 0.6, max(ys.values()) + 0.6)
    ax.grid(axis="x", color=GRID, lw=0.4)
    ax.set_axisbelow(True)


def zero_line(ax, vertical=True):
    (ax.axvline if vertical else ax.axhline)(0, color=INK, lw=0.6, zorder=1.5)


def interval(ax, y, lo, hi, color, zorder=2):
    ax.hlines(y, lo, hi, color=color, lw=0.9, zorder=zorder, capstyle="butt")


def control_band(ax, y, lo, hi, half=0.26, zorder=1):
    """The range of random controls as a grey band behind a row."""
    ax.fill_between([lo, hi], y - half, y + half, color=BAND, lw=0, zorder=zorder)


def bounds(ax, lo, hi):
    """Draw the x spine and ticks from lo to hi only, so end markers are not cut."""
    ax.spines["bottom"].set_bounds(lo, hi)


def rnd(v):
    """Integer for labels, halves rounded up, with a typographic minus."""
    i = int(np.floor(v + 0.5))
    return f"$-${-i}" if i < 0 else f"{i}"


def heat_cmap():
    """White to orange to dark orange, for one-signed effect matrices."""
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("fp_heat", [(0.0, "#FFFFFF"), (0.55, ORANGE), (1.0, ORANGE_DARK)])


def save(fig, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
