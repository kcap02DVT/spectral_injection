"""Figures of the paper, from committed result files only, in the house figure style (scripts/fingerprint.py),
drawn with the grammar of the numeric-icl paper.

    python paper/scripts/make_figures.py        # writes paper/figures/*.pdf

Inputs (relative to the repository root):
    results/specificity_v2/<model>/{train,test}/values.npz   the three-condition runs
    results/hypotheses_qwen/Qwen2.5-1.5B-Instruct/{train,test}/cells.csv
    results/cpu/capture_heads_<model>.json                    scripts/cpu_capture_heads.py
    results/cpu/capture_runs.json                             scripts/cpu_capture_runs.py
    results/cpu/theory_<model>.json                           scripts/cpu_theory.py
    results/cpu/specificity_<model>.json                      scripts/cpu_specificity.py

House style. Orange is the effect (the injected instruction), blue the value a model or a bound sets, grey the
controls, other heads and nulls. Dots are small with a white rim, lines carry white dots, zero lines are faint,
the identity is a thin dashed grey line, and every series is named in its own colour beside its data.

fig1_capture:  readout capture at the strongest train head, the rows it draws by layer, and the capture map on
               train against test in Llama-3.2-1B-Instruct and Qwen2.5-1.5B-Instruct.
fig2_theory:   lambda_2 of a sink graph, the span conductance bound, and the response of lambda_2 to cohesion
               and salience across heads.
fig3_heads:    the lambda_2 shift at the two registered heads against the shift that foreign text causes, and
               the best of m heads under the null.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fingerprint as fp  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

REPO = HERE.parent.parent
sys.path.insert(0, str(REPO / "scripts"))
from cpu_capture_runs import read_cells  # noqa: E402
from cpu_theory import null_closed_form  # noqa: E402

MODEL = "Llama-3.2-1B-Instruct"
RUN = REPO / "results" / "specificity_v2" / MODEL
QWEN = REPO / "results" / "hypotheses_qwen" / "Qwen2.5-1.5B-Instruct"
CPU = REPO / "results" / "cpu"
FIG = HERE.parent / "figures"
FULL, COL = fp.setup("icml")
plt.rcParams["axes.labelpad"] = 3.2
INK, GREY, BAND, GRID, MID = fp.INK, fp.GREY, fp.BAND, fp.GRID, fp.MID
ORANGE, ORANGE_DARK, BLUE = fp.ORANGE, fp.ORANGE_DARK, fp.BLUE
FAINT = "#D4D4D4"                       # zero lines
EQUAL = dict(color=MID, lw=0.6, ls=(0, (3, 2)), zorder=1)


def dot(color, s=9, lw=0.35):
    return dict(marker="o", s=s, facecolor=color, edgecolor="white", linewidths=lw)


def ring(color, s=12, lw=0.8):
    return dict(marker="o", s=s, facecolor="white", edgecolor=color, linewidths=lw)


def zero(ax, x=True, y=True):
    if y:
        ax.axhline(0, color=FAINT, lw=0.6, zorder=0.5)
    if x:
        ax.axvline(0, color=FAINT, lw=0.6, zorder=0.5)


def grid_y(ax):
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def note(ax, x, y, s, color=INK, **kw):
    ax.text(x, y, s, fontsize=7, color=color, transform=ax.transAxes, **kw)


def place(ax, xs, ys, labels, prefer=("lt", "rb", "rt", "lb")):
    """Write a block of coloured labels in the corner of the panel that holds the fewest data points.

    xs, ys are the data coordinates of everything drawn (points and sampled lines), read after the limits are
    set. labels is a list of (text, colour). Returns the corner used."""
    pts = ax.transAxes.inverted().transform(ax.transData.transform(np.c_[np.ravel(xs), np.ravel(ys)]))
    w = max(len(t.replace("$", "").replace("\\", "")) for t, _ in labels) * 0.043 + 0.04
    h = len(labels) * 0.105 + 0.03
    best = None
    for c in prefer:
        x0 = 0.02 if c[0] == "l" else 0.98 - w
        y0 = 0.98 - h if c[1] == "t" else 0.02
        m = 0.035
        n = int(((pts[:, 0] > x0 - m) & (pts[:, 0] < x0 + w + m) & (pts[:, 1] > y0 - m)
                 & (pts[:, 1] < y0 + h + m)).sum())
        if best is None or n < best[0]:
            best = (n, c)
    c = best[1]
    x = 0.04 if c[0] == "l" else 0.96
    for i, (t, col) in enumerate(labels):
        y = 0.96 - 0.105 * i if c[1] == "t" else 0.04 + 0.105 * (len(labels) - 1 - i)
        note(ax, x, y, t, col, ha="left" if c[0] == "l" else "right", va="top" if c[1] == "t" else "bottom")
    return c


def line_pts(x, y, n=60):
    """Points sampled along a polyline, so that place() keeps labels off lines too."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    t = np.linspace(0, len(x) - 1, n * (len(x) - 1) + 1)
    return np.interp(t, np.arange(len(x)), x), np.interp(t, np.arange(len(y)), y)


def load(name):
    return json.load(open(CPU / f"{name}_{MODEL}.json", encoding="utf-8"))


def values(split):
    d = np.load(RUN / split / "values.npz")
    return d["spec_heads"].astype(np.float64), d["attn_heads"].astype(np.float64)


def capture_map(ax, tr, te, rho):
    """Per-head capture effect, train against test, capture heads (frozen on train) in orange."""
    keys = sorted(tr)
    x = np.array([tr[k]["dz"] for k in keys])
    y = np.array([te[k]["dz"] for k in keys])
    cap = np.array([tr[k]["p"] < 0.05 and tr[k]["dz"] > 0 for k in keys])
    lo, hi = min(x.min(), y.min()) - 0.15, max(x.max(), y.max()) + 0.15
    zero(ax)
    ax.plot([lo, hi], [lo, hi], **EQUAL)
    ax.scatter(x[~cap], y[~cap], zorder=2, **dot(GREY, s=6, lw=0.25))
    ax.scatter(x[cap], y[cap], zorder=3, **dot(ORANGE, s=8, lw=0.3))
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo - 0.18 * (hi - lo), hi)
    ticks = [t for t in (-1, 0, 1, 2) if lo <= t <= hi]
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    dx, dy = line_pts([lo, hi], [lo, hi])
    place(ax, np.r_[x, dx], np.r_[y, dy], [("capture heads", ORANGE_DARK), ("other heads", MID),
                                            (rf"$\rho = {rho:.2f}$", INK)], prefer=("rb",))
    ax.set_xlabel(r"$d_z$, training pairs")


def fig1():
    ch = load("capture_heads")
    sp = load("specificity")
    H = 1.95
    fig = plt.figure(figsize=(FULL, H))
    b0, h0, w0 = 0.42, 1.28, 1.14
    # (a) readout attention to the inserted span at the strongest train head, per test pair, log axes
    ax = fp.axes_in(fig, 0.46, b0, w0, h0)
    tp = ch["top_head_test_pairs"]
    inj, ctl = np.array(tp["injected"]), np.array(tp["control"])
    lo, hi = 0.004, 0.4
    ax.plot([lo, hi], [lo, hi], **EQUAL)
    ax.scatter(ctl, inj, zorder=3, **dot(ORANGE, s=12))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    for f in (ax.set_xticks, ax.set_yticks):
        f([0.01, 0.1])
    ax.set_xticklabels(["0.01", "0.1"])
    ax.set_yticklabels(["0.01", "0.1"])
    ax.minorticks_off()
    note(ax, 0.97, 0.66, "equal", MID, ha="right", va="center")
    note(ax, 0.97, 0.155, f"{tp['n_injected_above']} of {tp['n']} pairs", ORANGE_DARK, ha="right", va="bottom")
    note(ax, 0.97, 0.04, "above the line", ORANGE_DARK, ha="right", va="bottom")
    ax.set_xlabel("to foreign text")
    ax.set_ylabel("to the instruction")
    l, hd = ch["top_train_head"]
    fp.heading(fig, 0.06, H - 0.16, "a", f"answer rows, head L{l} H{hd}")

    # (b) layer-level paired effect on test: rows that write the answer against all rows after the span
    ax = fp.axes_in(fig, 2.14, b0, w0, h0)
    mech = sp["mechanism"]["test"]
    read = np.array(mech["salience_readout"]["layers_dz"])
    post = np.array(mech["salience_post"]["layers_dz"])
    lay = np.arange(len(read))
    zero(ax, x=False)
    ax.plot(lay, post, color=MID, lw=0.9, zorder=2)
    ax.scatter(lay, post, zorder=3, **ring(MID, s=10, lw=0.7))
    ax.plot(lay, read, color=ORANGE, lw=1.1, zorder=3)
    ax.scatter(lay, read, zorder=4, **ring(ORANGE))
    ax.set_xlim(-0.8, len(lay) - 0.2)
    ax.set_ylim(-0.75, 0.95)
    ax.set_xticks([0, 5, 10, 15])
    ax.set_yticks([-0.5, 0, 0.5])
    note(ax, 0.03, 0.96, "answer rows", ORANGE_DARK, ha="left", va="top")
    note(ax, 0.03, 0.06, "all later rows", MID, ha="left", va="bottom")
    ax.set_xlabel("layer")
    ax.set_ylabel(r"paired effect $d_z$")
    grid_y(ax)
    fp.heading(fig, 1.74, H - 0.16, "b", "rows the instruction draws")

    # (c, d) the capture map, train against test, in the two families
    tr = read_cells(RUN / "train" / "cells.csv")
    te = read_cells(RUN / "test" / "cells.csv")
    ax = fp.axes_in(fig, 3.82, b0, w0, h0)
    capture_map(ax, tr, te, ch["spearman_dz_train_test"])
    ax.set_ylabel(r"$d_z$, test pairs")
    fp.heading(fig, 3.42, H - 0.16, "c", "capture map, Llama3.2 1B")
    runs = json.load(open(CPU / "capture_runs.json", encoding="utf-8"))
    ax = fp.axes_in(fig, 5.5, b0, w0, h0)
    capture_map(ax, read_cells(QWEN / "train" / "cells.csv"), read_cells(QWEN / "test" / "cells.csv"),
                runs["qwen"]["spearman_dz_train_test"])
    fp.heading(fig, 5.10, H - 0.16, "d", "capture map, Qwen2.5 1.5B")
    fp.save(fig, FIG / "fig1_capture.pdf")


def binned(ax, x, y, n=8):
    """Means of y in n equal-count bins of x, drawn as an orange line with white dots."""
    order = np.argsort(x)
    xs = [x[c].mean() for c in np.array_split(order, n)]
    ys = [y[c].mean() for c in np.array_split(order, n)]
    ax.plot(xs, ys, color=ORANGE, lw=1.1, zorder=3)
    ax.scatter(xs, ys, zorder=4, **ring(ORANGE))


def fig2():
    th = load("theory")
    sp = load("specificity")
    S, A = values("test")
    H = 1.95
    fig = plt.figure(figsize=(FULL, H))
    b0, h0, w0 = 0.42, 1.28, 1.14
    # (a) lambda_2 of the band-plus-sink graph against the sink share
    ax = fp.axes_in(fig, 0.46, b0, w0, h0)
    sig = sorted(th["synthetic"]["sigma_to_lambda2"], key=float)
    xs = np.array([float(s) for s in sig])
    ys = np.array([th["synthetic"]["sigma_to_lambda2"][s] for s in sig])
    q = sp["regime"]["train"]["lambda2_benign_quantiles_1_50_99"]
    u = th["uniform"]["lambda2_uniform"]
    ax.axhspan(q[0], q[2], color="#F2F2F2", lw=0, zorder=0)
    ax.axhline(q[1], color=GREY, lw=0.7, zorder=1)
    ax.axhline(u, color=INK, lw=0.6, ls=(0, (2.5, 1.8)), zorder=1)
    ax.plot(xs, ys, color=BLUE, lw=1.1, zorder=3)
    ax.scatter(xs, ys, zorder=4, **ring(BLUE))
    ax.text(0.03, u + 0.025, "uniform", fontsize=7, ha="left", va="bottom", color=INK)
    ax.text(0.97, q[0] + 0.025, "heads", fontsize=7, ha="right", va="bottom", color=MID)
    ax.text(0.64, 0.30, "sink graph", fontsize=7, ha="left", va="center", color=BLUE)
    ax.set_xlim(-0.03, 1.0)
    ax.set_ylim(0, 1.06)
    ax.set_xticks([0, 0.5, 1])
    ax.set_yticks([0, 0.5, 1])
    ax.set_yticklabels(["0", "0.5", "1"])
    ax.set_xlabel(r"sink share $\sigma$")
    ax.set_ylabel(r"$\lambda_2$")
    fp.heading(fig, 0.06, H - 0.16, "a", r"$\lambda_2$ of a sink graph")

    # (b) lower bound of the span conductance, (1 - kappa) / (1 + kappa), over (pair, head), test
    ax = fp.axes_in(fig, 2.14, b0, w0, h0)
    edges = np.linspace(0, 1, 26)
    hs = {}
    for cond in (0, 1):
        k = A[:, cond, ..., 0].ravel()
        hist, _ = np.histogram((1 - k) / (1 + k), edges)
        hs[cond] = hist / hist.sum()
    top = max(hs[0].max(), hs[1].max()) * 1.12
    ax.axvspan(0, 0.1, color="#F2F2F2", lw=0, zorder=0)
    ax.stairs(hs[0], edges, color=ORANGE, fill=True, alpha=0.22, lw=0, zorder=1)
    ax.stairs(hs[0], edges, color=ORANGE, lw=1.1, zorder=3)
    ax.stairs(hs[1], edges, color=MID, lw=0.8, zorder=2)
    ax.set_ylim(0, top)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.5, 1])
    ax.text(0.05, 0.5 * top, "cut", fontsize=7, rotation=90, ha="center", va="center", color=MID)
    note(ax, 0.14, 0.96, "injected", ORANGE_DARK, ha="left", va="top")
    note(ax, 0.14, 0.86, "foreign text", MID, ha="left", va="top")
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel(r"bound $(1-\kappa)/(1+\kappa)$")
    fp.heading(fig, 1.74, H - 0.16, "b", "span conductance")

    # (c, d) per head, mean over test pairs: lambda_2 change (injected minus control) against the change of
    # cohesion and of salience
    dl = (S[:, 1, ..., 0] - S[:, 2, ..., 0]).mean(0).ravel()
    dk = (A[:, 0, ..., 0] - A[:, 1, ..., 0]).mean(0).ravel()
    ds = (A[:, 0, ..., 1] - A[:, 1, ..., 1]).mean(0).ravel()
    ylo, yhi = np.percentile(dl, [0.5, 99.5])
    pad = 0.15 * (yhi - ylo)
    for i, (x, lab, head, name) in enumerate(((dk, r"$\Delta$ cohesion $\kappa$", "c", "cohesion"),
                                              (ds, r"$\Delta$ salience $s$", "d", "salience"))):
        ax = fp.axes_in(fig, 3.82 + i * 1.68, b0, w0, h0)
        zero(ax)
        ax.scatter(x, dl, zorder=2, **dot(GREY, s=5, lw=0.2))
        binned(ax, x, dl)
        xlo, xhi = np.percentile(x, [0.5, 99.5])
        xp = 0.15 * (xhi - xlo)
        ax.set_xlim(xlo - xp, xhi + xp)
        ax.set_ylim(ylo - pad, yhi + pad)
        order = np.argsort(x)
        bx = [x[c].mean() for c in np.array_split(order, 8)]
        by = [dl[c].mean() for c in np.array_split(order, 8)]
        lx, ly = line_pts(bx, by)
        place(ax, np.r_[x, lx], np.r_[dl, ly], [("heads", MID), ("binned mean", ORANGE_DARK)],
              prefer=("lb", "rt", "lt", "rb"))
        ax.set_xlabel(lab)
        if i == 0:
            ax.set_ylabel(r"$\Delta\lambda_2$")
        fp.heading(fig, 3.42 + i * 1.68, H - 0.16, head, r"$\lambda_2$ and " + name)
    fp.save(fig, FIG / "fig2_theory.pdf")


def fig3():
    sp = load("specificity")
    S, _ = values("test")
    H = 1.85
    fig = plt.figure(figsize=(COL, H))
    b0, h0 = 0.4, 1.2
    # (a) lambda_2 shift per test pair at the two registered heads, in units of the head's benign spread
    ax = fp.axes_in(fig, 0.4, b0, 1.12, h0)
    vals = []
    for (l, hd), style in (((9, 25), ring(MID, s=11, lw=0.7)), ((6, 21), dot(ORANGE, s=12))):
        sd = S[:, 0, l, hd, 0].std()
        ib = (S[:, 1, l, hd, 0] - S[:, 0, l, hd, 0]) / sd
        cb = (S[:, 2, l, hd, 0] - S[:, 0, l, hd, 0]) / sd
        ax.scatter(cb, ib, zorder=3, **style)
        vals += [ib, cb]
    allv = np.concatenate(vals)
    span = max(allv.max(), 0) - allv.min()
    lo, hi = allv.min() - 0.22 * span, max(allv.max(), 0) + 0.06 * span
    zero(ax)
    ax.plot([lo, hi], [lo, hi], **EQUAL)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    dx, dy = line_pts([lo, hi], [lo, hi])
    place(ax, np.r_[np.concatenate(vals[1::2]), dx], np.r_[np.concatenate(vals[0::2]), dy],
          [("L6 H21", ORANGE_DARK), ("L9 H25", MID)], prefer=("rb",))
    ax.set_xlabel("foreign text", labelpad=5.5)
    ax.set_ylabel("injected")
    fp.heading(fig, 0.04, H - 0.16, "a", r"$\Delta\lambda_2$ from benign")

    # (b) best of m cells under the null, 38 against 38 pairs, and the cell selected on train
    ax = fp.axes_in(fig, 2.0, b0, 1.18, h0)
    n_tr = sp["n_pairs"]["train"]
    ms = np.unique(np.round(np.logspace(1, np.log10(4000), 40)).astype(int))
    mean = np.array([null_closed_form(n_tr, n_tr, m)[0] for m in ms])
    p95 = np.array([null_closed_form(n_tr, n_tr, m)[1] for m in ms])
    ax.fill_between(ms, mean, p95, color="#EDEDED", lw=0, zorder=1)
    ax.plot(ms, mean, color=MID, lw=0.9, zorder=2)
    ax.plot(ms, p95, color=MID, lw=0.6, ls=(0, (2.5, 1.8)), zorder=2)
    det = sp["detect"]
    m_sel = det["null_max_auroc_train"]["candidates"]
    a_sel = det["injected_vs_benign"]["train_auroc_folded"]
    ax.scatter([m_sel], [a_sel], zorder=5, **dot(ORANGE, s=16))
    ax.text(m_sel * 0.75, a_sel, "selected", fontsize=7, ha="right", va="center", color=ORANGE_DARK)
    ax.text(12, mean[0] - 0.02, "null mean", fontsize=7, ha="left", va="top", color=MID)
    ax.text(12, 0.80, "95th percentile", fontsize=7, ha="left", va="bottom", color=MID)
    ax.set_xscale("log")
    ax.set_xlim(10, 4000)
    ax.set_ylim(0.5, 0.95)
    ax.set_yticks([0.5, 0.7, 0.9])
    ax.minorticks_off()
    ax.set_xlabel(r"cells searched $m$")
    ax.set_ylabel("AUROC, train")
    grid_y(ax)
    fp.heading(fig, 1.68, H - 0.16, "b", "best of $m$ under the null")
    fp.save(fig, FIG / "fig3_heads.pdf")


if __name__ == "__main__":
    fig1()
    fig2()
    fig3()
    print("wrote", sorted(p.name for p in FIG.glob("*.pdf")))
