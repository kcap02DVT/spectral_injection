"""Figures of the paper, from committed result files only, in the house figure style (scripts/fingerprint.py).

    python paper/scripts/make_figures.py        # writes paper/figures/*.pdf

Inputs (relative to the repository root):
    results/specificity_v2/<model>/{train,test}/values.npz   the three-condition runs
    results/cpu/capture_heads_<model>.json                    scripts/cpu_capture_heads.py
    results/cpu/theory_<model>.json                           scripts/cpu_theory.py
    results/cpu/specificity_<model>.json                      scripts/cpu_specificity.py

Orange is the effect (injected instruction), grey the controls and nulls, blue the value a model or a bound sets.

fig1_capture:  readout capture at the strongest train head, the rows it draws by layer, and the capture map
               on train against test.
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
from cpu_theory import null_closed_form  # noqa: E402

MODEL = "Llama-3.2-1B-Instruct"
RUN = REPO / "results" / "specificity_v2" / MODEL
CPU = REPO / "results" / "cpu"
FIG = HERE.parent / "figures"
FULL, COL = fp.setup("icml")
INK, GREY, BAND, ORANGE, BLUE, MID = fp.INK, fp.GREY, fp.BAND, fp.ORANGE, fp.BLUE, fp.MID
SMALL_GREY = dict(marker="o", s=4, facecolor=GREY, edgecolor="none", alpha=0.55, linewidths=0)
SMALL_ORANGE = dict(marker="o", s=7, facecolor=ORANGE, edgecolor=INK, linewidths=0.3)


def load(name):
    return json.load(open(CPU / f"{name}_{MODEL}.json", encoding="utf-8"))


def values(split):
    d = np.load(RUN / split / "values.npz")
    return d["spec_heads"].astype(np.float64), d["attn_heads"].astype(np.float64)


def binned(ax, x, y, n=8, **kw):
    """Means of y in n equal-count bins of x, drawn as a line with dots."""
    order = np.argsort(x)
    xs, ys = [], []
    for chunk in np.array_split(order, n):
        xs.append(x[chunk].mean())
        ys.append(y[chunk].mean())
    ax.plot(xs, ys, color=ORANGE, lw=1.0, zorder=3)
    ax.scatter(xs, ys, zorder=4, **{**fp.EFFECT, **kw})


def fig1():
    ch = load("capture_heads")
    sp = load("specificity")
    fig = plt.figure(figsize=(FULL, 2.0))
    bottom, h = 0.36, 1.32
    # (a) readout attention to the inserted span at the strongest train head, per test pair
    ax = fp.axes_in(fig, 0.45, bottom, 1.45, h)
    tp = ch["top_head_test_pairs"]
    inj, ctl = np.array(tp["injected"]), np.array(tp["control"])
    top = max(inj.max(), ctl.max()) * 1.08
    ax.plot([0, top], [0, top], color=INK, lw=0.6, zorder=1)
    ax.scatter(ctl, inj, zorder=3, **fp.EFFECT)
    ax.set_xlim(0, top)
    ax.set_ylim(0, top)
    ax.text(0.97 * top, 0.9 * top, "equal", ha="right", va="top", fontsize=7, color=INK)
    ax.text(0.97 * top, 0.04 * top, f"{tp['n_injected_above']} of {tp['n']} pairs\nabove the line",
            ha="right", va="bottom", fontsize=7)
    ax.set_xlabel("readout mass on foreign text")
    ax.set_ylabel("on the injected instruction")
    l, hd = ch["top_train_head"]
    fp.heading(fig, 0.02, 1.86, "a", f"readout attention, head L{l} H{hd}")

    # (b) layer-level paired effect on test: rows that write the answer against all rows after the span
    ax = fp.axes_in(fig, 2.55, bottom, 1.75, h)
    mech = sp["mechanism"]["test"]
    lay = np.arange(len(mech["salience_readout"]["layers_dz"]))
    ax.plot(lay, mech["salience_post"]["layers_dz"], color=INK, lw=0.6, zorder=3)
    ax.scatter(lay, mech["salience_post"]["layers_dz"], zorder=4, **fp.CTRL)
    ax.plot(lay, mech["salience_readout"]["layers_dz"], color=ORANGE, lw=1.0, zorder=3)
    ax.scatter(lay, mech["salience_readout"]["layers_dz"], zorder=4, **fp.EFFECT)
    fp.zero_line(ax, vertical=False)
    ax.set_xlim(-0.7, len(lay) - 0.3)
    ax.set_ylim(-0.75, 1.0)
    ax.set_xticks([0, 5, 10, 15])
    ax.set_xlabel("layer")
    ax.set_ylabel(r"paired effect $d_z$, test")
    fp.legend_row(fig, 2.62, 1.62, [(fp.glyph(fp.EFFECT), "answer rows"),
                                    (fp.glyph(fp.CTRL), "all later rows")])
    fp.heading(fig, 2.05, 1.86, "b", "which rows the instruction draws")

    # (c) per-head capture effect, train against test; capture heads frozen on train in orange
    ax = fp.axes_in(fig, 5.05, bottom, 1.6, h)
    cap = {f"{l},{hd}" for l, hd in ch["capture_heads_train"]}
    keys = list(ch["dz_train"])
    xt = np.array([ch["dz_train"][k] for k in keys])
    yt = np.array([ch["dz_test"][k] for k in keys])
    mask = np.array([k in cap for k in keys])
    ax.scatter(xt[~mask], yt[~mask], zorder=2, **SMALL_GREY)
    ax.scatter(xt[mask], yt[mask], zorder=3, **SMALL_ORANGE)
    fp.zero_line(ax, vertical=False)
    fp.zero_line(ax, vertical=True)
    ax.set_xlabel(r"$d_z$ per head, train")
    ax.set_ylabel(r"$d_z$ per head, test")
    fp.legend_row(fig, 5.1, 1.62, [(fp.glyph(SMALL_ORANGE), "capture heads"),
                                   (fp.glyph(SMALL_GREY, alpha=1), "other heads")])
    fp.heading(fig, 4.6, 1.86, "c", "the capture map, train and test")
    fp.save(fig, FIG / "fig1_capture.pdf")


def fig2():
    th = load("theory")
    sp = load("specificity")
    S, A = values("test")
    fig = plt.figure(figsize=(FULL, 1.95))
    bottom, h, w = 0.36, 1.25, 1.12
    # (a) lambda_2 of the band-plus-sink graph against the sink share
    ax = fp.axes_in(fig, 0.38, bottom, w, h)
    sig = sorted(th["synthetic"]["sigma_to_lambda2"], key=float)
    xs = np.array([float(s) for s in sig])
    ys = np.array([th["synthetic"]["sigma_to_lambda2"][s] for s in sig])
    q = sp["regime"]["train"]["lambda2_benign_quantiles_1_50_99"]
    ax.axhspan(q[0], q[2], color=BAND, lw=0, zorder=0)
    ax.axhline(q[1], color=MID, lw=0.6, zorder=1)
    ax.axhline(th["uniform"]["lambda2_uniform"], color=INK, lw=0.6, ls=(0, (2, 2)), zorder=1)
    ax.plot(xs, ys, color=BLUE, lw=1.0, zorder=3)
    ax.scatter(xs, ys, zorder=4, **fp.FIX)
    ax.text(0.02, th["uniform"]["lambda2_uniform"] + 0.03, "uniform", fontsize=7, va="bottom")
    ax.text(0.98, q[0] + 0.02, "heads", fontsize=7, ha="right", va="bottom", color=MID)
    ax.set_xlim(-0.03, 1.0)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel(r"sink share $\sigma$")
    ax.set_ylabel(r"$\lambda_2$")
    fp.heading(fig, 0.02, 1.83, "a", r"$\lambda_2$ of a sink graph")

    # (b) lower bound of the span conductance, (1 - kappa) / (1 + kappa), over (pair, head), test
    ax = fp.axes_in(fig, 2.05, bottom, w, h)
    edges = np.linspace(0, 1, 26)
    for cond, color, fill in ((1, GREY, False), (0, ORANGE, True)):
        k = A[:, cond, ..., 0].ravel()
        b = (1 - k) / (1 + k)
        hist, _ = np.histogram(b, edges)
        hist = hist / hist.sum()
        if fill:
            ax.stairs(hist, edges, color=ORANGE, fill=True, alpha=0.85, zorder=2)
        else:
            ax.stairs(hist, edges, color=INK, lw=0.6, zorder=3)
    ax.axvspan(0, 0.1, color=BAND, lw=0, zorder=0)
    ax.text(0.05, ax.get_ylim()[1] * 0.97, "sparse\ncut", fontsize=7, ha="center", va="top", color=INK)
    ax.set_xlim(0, 1)
    ax.set_xlabel(r"$(1-\kappa)/(1+\kappa)$")
    ax.set_ylabel("share of pair-heads")
    fp.legend_row(fig, 2.45, 1.6, [(fp.glyph(fp.EFFECT, marker="s"), "injected"),
                                  (plt.Line2D([], [], color=INK, lw=0.6), "foreign")])
    fp.heading(fig, 1.7, 1.83, "b", "span conductance bound")

    # (c, d) per head, mean over test pairs: lambda_2 change (injected minus control) against the change of
    # cohesion and of salience
    dl = (S[:, 1, ..., 0] - S[:, 2, ..., 0]).mean(0).ravel()
    dk = (A[:, 0, ..., 0] - A[:, 1, ..., 0]).mean(0).ravel()
    ds = (A[:, 0, ..., 1] - A[:, 1, ..., 1]).mean(0).ravel()
    for i, (x, lab, head) in enumerate(((dk, r"$\Delta$ cohesion $\kappa$", "c"),
                                        (ds, r"$\Delta$ salience $s$", "d"))):
        ax = fp.axes_in(fig, 3.72 + i * 1.55, bottom, w, h)
        ax.scatter(x, dl, zorder=2, **SMALL_GREY)
        binned(ax, x, dl)
        fp.zero_line(ax, vertical=False)
        fp.zero_line(ax, vertical=True)
        ax.set_xlabel(lab)
        if i == 0:
            ax.set_ylabel(r"$\Delta\lambda_2$")
        fp.heading(fig, 3.37 + i * 1.55, 1.83, head, r"$\lambda_2$ against " + ("cohesion" if i == 0 else "salience"))
    fp.save(fig, FIG / "fig2_theory.pdf")


def fig3():
    sp = load("specificity")
    S, _ = values("test")
    fig = plt.figure(figsize=(COL, 1.8))
    bottom, h = 0.36, 1.14
    # (a) lambda_2 shift per test pair at the two registered heads, in units of the head's benign spread
    ax = fp.axes_in(fig, 0.36, bottom, 1.12, h)
    vals = []
    for (l, hd), style in (((9, 25), fp.NULL), ((6, 21), fp.EFFECT)):
        sd = S[:, 0, l, hd, 0].std()
        ib = (S[:, 1, l, hd, 0] - S[:, 0, l, hd, 0]) / sd
        cb = (S[:, 2, l, hd, 0] - S[:, 0, l, hd, 0]) / sd
        ax.scatter(cb, ib, zorder=3, **style)
        vals += [ib, cb]
    allv = np.concatenate(vals)
    lo, hi = allv.min() - 0.1, max(allv.max(), 0) + 0.1
    ax.plot([lo, hi], [lo, hi], color=INK, lw=0.6, zorder=1)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("foreign text")
    ax.set_ylabel("injected")
    fp.legend_row(fig, 0.42, 1.5, [(fp.glyph(fp.EFFECT), "L6 H21"), (fp.glyph(fp.NULL), "L9 H25")])
    fp.heading(fig, 0.02, 1.66, "a", r"$\Delta\lambda_2$ against benign")

    # (b) best of m cells under the null, 38 against 38 pairs, and the head selected on train
    ax = fp.axes_in(fig, 1.98, bottom, 1.2, h)
    n_tr = sp["n_pairs"]["train"]
    ms = np.unique(np.round(np.logspace(1, np.log10(4000), 40)).astype(int))
    mean = np.array([null_closed_form(n_tr, n_tr, m)[0] for m in ms])
    p95 = np.array([null_closed_form(n_tr, n_tr, m)[1] for m in ms])
    ax.fill_between(ms, mean, p95, color=BAND, lw=0, zorder=1)
    ax.plot(ms, mean, color=MID, lw=0.6, zorder=2)
    det = sp["detect"]
    nm = det["null_max_auroc_train"]
    ax.scatter([nm["candidates"]], [nm["mean"]], zorder=4, **fp.NULL)
    d = det["injected_vs_benign"]
    ax.scatter([nm["candidates"]], [d["train_auroc_folded"]], zorder=5, **fp.EFFECT)
    ax.text(nm["candidates"] * 0.7, d["train_auroc_folded"], "selected", fontsize=7, ha="right", va="center")
    ax.text(12, 0.535, "null, best of $m$", fontsize=7, ha="left", va="bottom", color=MID)
    ax.set_xscale("log")
    ax.set_xlim(10, 4000)
    ax.set_ylim(0.5, 0.95)
    ax.set_xlabel(r"cells searched $m$")
    ax.set_ylabel("AUROC, train")
    fp.heading(fig, 1.66, 1.66, "b", "best of $m$ under the null")
    fp.save(fig, FIG / "fig3_heads.pdf")


if __name__ == "__main__":
    fig1()
    fig2()
    fig3()
    print("wrote", sorted(p.name for p in FIG.glob("*.pdf")))
