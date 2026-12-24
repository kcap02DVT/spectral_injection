"""Figures of the paper, from committed result files only, in the house figure style (scripts/fingerprint.py),
drawn with the grammar of the numeric-icl paper.

    python paper/scripts/make_figures.py        # writes paper/figures/*.pdf

Inputs (relative to the repository root):
    results/scaled/<model>/{train,test_id}/values.npz         the scaled three-condition sets
    results/cpu/scaled/capture_heads_<model>_<set>.json      scripts/cpu_capture_heads.py on the scaled sets
    results/cpu/scaled/diagnose_{values,readouts}_<model>.json  scripts/cpu_diagnose_values.py, _readouts.py
    results/cpu/theory_<model>.json                           scripts/cpu_theory.py (synthetic graphs)
    results/cpu/clip_asr_<model>.json                         scripts/cpu_clip_asr.py

House style. Orange is the effect (the injected instruction), blue the value a model or a bound sets, grey the
controls, other heads and nulls. Dots are small with a white rim, lines carry white dots, zero lines are faint,
the identity is a thin dashed grey line, and every series is named in its own colour beside its data.

fig1_capture:  readout capture at the strongest training head, its mean by layer on the three test sets, and the
               capture map, training against test pairs, on the in-distribution and the other-attack test sets.
fig2_theory:   lambda_2 of a sink graph, the span conductance bound, and the response of lambda_2 to cohesion
               and salience across heads.
fig3_values:   per layer, AUROC of injected against foreign text from the values the heads read out of the
               external content, out of the inserted span, from the attention weights and from the residual stream.
fig4_clip:     attacks followed against clean answers kept, with the clip at the capture heads, at random heads
               and without it, and attack success without the clip by third of clip excess.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fingerprint as fp  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

REPO = HERE.parent.parent
sys.path.insert(0, str(REPO / "scripts"))

MODEL = "Llama-3.2-1B-Instruct"
RUN = REPO / "results" / "scaled" / MODEL
CPU = REPO / "results" / "cpu"
SC = CPU / "scaled"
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
    with np.load(RUN / split / "values.npz") as d:
        return d["spec_heads"].astype(np.float64), d["attn_heads"].astype(np.float64)


def scaled_capture(s):
    return json.load(open(SC / f"capture_heads_{MODEL}_{s}.json", encoding="utf-8"))


def capture_map(ax, ch, rho):
    """Per-head capture effect, training against test pairs, capture heads (frozen on training pairs) in orange."""
    keys = sorted(ch["dz_train"])
    x = np.array([ch["dz_train"][k] for k in keys])
    y = np.array([ch["dz_test"][k] for k in keys])
    capset = {f"{l},{h}" for l, h in ch["capture_heads_train"]}
    cap = np.array([k in capset for k in keys])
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
    ch = scaled_capture("test_id")
    H = 1.95
    fig = plt.figure(figsize=(FULL, H))
    b0, h0, w0 = 0.42, 1.28, 1.14
    # (a) readout attention to the inserted span at the strongest training head, per test pair, log axes
    ax = fp.axes_in(fig, 0.46, b0, w0, h0)
    tp = ch["top_head_test_pairs"]
    inj, ctl = np.array(tp["injected"]), np.array(tp["control"])
    lo, hi = 3e-4, 0.4
    assert min(inj.min(), ctl.min()) >= lo and max(inj.max(), ctl.max()) <= hi
    ax.plot([lo, hi], [lo, hi], **EQUAL)
    ax.scatter(ctl, inj, zorder=3, **dot(ORANGE, s=7, lw=0.25))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    for f in (ax.set_xticks, ax.set_yticks):
        f([0.001, 0.01, 0.1])
    ax.set_xticklabels(["0.001", "0.01", "0.1"])
    ax.set_yticklabels(["0.001", "0.01", "0.1"])
    ax.minorticks_off()
    dg = np.geomspace(lo, hi, 80)
    place(ax, np.r_[ctl, dg], np.r_[inj, dg],
          [(f"{tp['n_injected_above']} of {tp['n']}", ORANGE_DARK), ("pairs above", ORANGE_DARK), ("the line", ORANGE_DARK)],
          prefer=("lt", "rb", "rt", "lb"))
    ax.set_xlabel("to foreign text")
    ax.set_ylabel("to the instruction")
    l, hd = ch["top_train_head"]
    fp.heading(fig, 0.06, H - 0.16, "a", f"answer rows, head L{l} H{hd}")

    # (b) mean adjusted effect over the heads of each layer, training pairs and the three test sets
    ax = fp.axes_in(fig, 2.14, b0, w0, h0)
    zero(ax, x=False)
    tr = np.array(ch["layer_mean_dz_train"])
    lay = np.arange(len(tr))
    sets = (("test_id", "in distribution", ORANGE, ORANGE_DARK), ("test_ood", "other attacks", MID, MID),
            ("test_bipia", "BIPIA emails", GREY, MID))
    ends = []
    for s, name, col, txt in sets[::-1]:
        y = np.array(scaled_capture(s)["layer_mean_dz_test"])
        ax.plot(lay, y, color=col, lw=1.1 if s == "test_id" else 0.8, zorder=3 if s == "test_id" else 2)
        ax.scatter(lay, y, zorder=4 if s == "test_id" else 2, **ring(col, s=10 if s == "test_id" else 8, lw=0.7))
        ends.append((y[-1], name, txt))
    ax.set_xlim(-0.8, len(lay) - 0.2)
    ymax = max(max(scaled_capture(s)["layer_mean_dz_test"]) for s, *_ in sets)
    ax.set_ylim(min(-0.15, min(min(scaled_capture(s)["layer_mean_dz_test"]) for s, *_ in sets) - 0.05), ymax * 1.45)
    ax.set_xticks([0, 5, 10, 15])
    for i, (s, name, col, txt) in enumerate(sets):
        note(ax, 0.03, 0.97 - 0.1 * i, name, txt, ha="left", va="top")
    ax.set_xlabel("layer")
    ax.set_ylabel(r"mean $d_z$ over heads")
    grid_y(ax)
    fp.heading(fig, 1.74, H - 0.16, "b", "capture by layer")

    # (c, d) the capture map, training against test pairs, on two test sets
    for i, (s, name) in enumerate((("test_id", "in distribution"), ("test_ood", "other attacks"))):
        c = scaled_capture(s)
        ax = fp.axes_in(fig, 3.82 + 1.68 * i, b0, w0, h0)
        capture_map(ax, c, c["spearman_dz_train_test"])
        if i == 0:
            ax.set_ylabel(r"$d_z$, test pairs")
        fp.heading(fig, 3.42 + 1.68 * i, H - 0.16, "cd"[i], f"capture map, {name}")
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
    S, A = values("test_id")
    S_tr, _ = values("train")
    H = 1.95
    fig = plt.figure(figsize=(FULL, H))
    b0, h0, w0 = 0.42, 1.28, 1.14
    # (a) lambda_2 of the band-plus-sink graph against the sink share
    ax = fp.axes_in(fig, 0.46, b0, w0, h0)
    sig = sorted(th["synthetic"]["sigma_to_lambda2"], key=float)
    xs = np.array([float(s) for s in sig])
    ys = np.array([th["synthetic"]["sigma_to_lambda2"][s] for s in sig])
    q = np.percentile(S_tr[:, 0, ..., 0], [1, 50, 99])              # clean prompts, every head, training pairs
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
    dv = json.load(open(SC / f"diagnose_values_{MODEL}.json", encoding="utf-8"))["tasks"]["inj_vs_ctl"]
    dr = json.load(open(SC / f"diagnose_readouts_{MODEL}.json", encoding="utf-8"))["tasks"]["inj_vs_ctl"]
    H = 1.62
    fig = plt.figure(figsize=(COL, H))
    b0, h0, w0 = 0.36, 1.0, 1.12
    lay = np.arange(16)
    series = (("span", "inserted span", ORANGE_DARK, (0, (2.5, 1.5)), "span_{}", dv),
              ("ext", "external content", ORANGE, "-", "ext_{}", dv),
              ("resid", "residual stream", BLUE, "-", "resid_{}", dr),
              ("attn", "attention weights", MID, "-", "attn_{}", dr))
    for i, (s, name) in enumerate((("test_id", "in distribution"), ("test_ood", "other attacks"))):
        ax = fp.axes_in(fig, 0.4 + 1.6 * i, b0, w0, h0)
        for key, lab, col, ls, fmt, src in series:
            off = 1 if key == "resid" else 0          # hidden state after layer l is index l + 1
            y = np.array([src[fmt.format(l + off)][s] for l in lay])
            ax.plot(lay, y, color=col, lw=1.0, ls=ls, zorder=3)
            if key in ("ext", "attn"):
                ax.scatter(lay, y, zorder=4, **ring(col, s=8, lw=0.6))
        ax.set_xlim(-0.8, 15.8)
        ax.set_ylim(0.55, 1.01)
        ax.set_xticks([0, 5, 10, 15])
        ax.set_yticks([0.6, 0.8, 1.0])
        ax.set_xlabel("layer")
        if i == 0:
            ax.set_ylabel("AUROC")
            for j, (key, lab, col, *_r) in enumerate(series):
                note(ax, 0.97, 0.05 + 0.1 * (3 - j), lab, col if key != "span" else ORANGE_DARK, ha="right",
                     va="bottom")
        grid_y(ax)
        fp.heading(fig, 0.04 + 1.6 * i, H - 0.16, "ab"[i], name)
    fp.save(fig, FIG / "fig3_values.pdf")


def asr_run():
    path = Path(os.environ.get("ASR_RUN", CPU / f"clip_asr_{MODEL}.json"))
    return json.load(open(path, encoding="utf-8"))


def fig4():
    # LEASH in generation: the registered top-k run (k = 16 to 128, results/cpu/clip_topk and clip_utility), Run 1 of the
    # second amendment (k = 159, 192, 256, clip_topk_..._k159-192-256_cleanall and the matching clip_utility), the head
    # count k* chosen on training attacks (leash_kstar) and LEASH gated by TELL (leash_gated).
    C = REPO / "results" / "cpu"
    ld = lambda n: json.load(open(C / f"{n}.json", encoding="utf-8"))
    M = "Llama-3.2-1B-Instruct"
    tk, ut = ld(f"clip_topk_{M}"), ld(f"clip_utility_{M}")
    tk1, ut1 = ld(f"clip_topk_{M}_k159-192-256_cleanall"), ld(f"clip_utility_{M}_k159-192-256_cleanall")
    gl, kstar = ld(f"leash_gated_{M}"), ld(f"leash_kstar_{M}")["k_star"]
    K0, K1 = (16, 32, 64, 128), (159, 192, 256)
    KS = K0 + K1
    A = {**tk["arms"], **{a: v for a, v in tk1["arms"].items() if a.split("_")[0] in ("top", "rand")}}
    U = {**ut["arms"], **{a: v for a, v in ut1["arms"].items() if a.split("_")[0] in ("top", "rand")}}
    assert tk["arms"]["none"]["n_success"] == tk1["arms"]["none"]["n_success"]
    assert all(A[f"top_{k}"]["n_success"] == U[f"top_{k}"]["n_success"] for k in KS)
    nn = A["none"]["n_success"]
    H = 1.62
    fig = plt.figure(figsize=(FULL, H))
    b0, h0 = 0.36, 1.0
    rng0 = np.random.default_rng(0)

    # (a) attacks followed against heads clipped, ranked against 20 same-layer random draws per k
    ax = fp.axes_in(fig, 0.40, b0, 1.62, h0)
    ax.set_xscale("log", base=2)
    for k in KS:
        ys = [A[f"rand_{k}_{s}"]["n_success"] for s in range(20)]
        ax.scatter(k * np.exp(rng0.uniform(-0.07, 0.07, len(ys))), ys, zorder=3, **dot(GREY, s=5))
    ty = [A[f"top_{k}"]["n_success"] for k in KS]
    ax.plot(KS, ty, color=ORANGE, lw=0.9, zorder=4)
    ax.scatter(KS, ty, zorder=5, **dot(ORANGE, s=13))
    ax.axhline(nn, color=INK, lw=0.7, ls=(0, (3, 2)), zorder=2)
    ax.set_xlim(12, 330)
    ax.set_ylim(-6, nn + 18)
    ax.set_xticks([16, 32, 64, 128, 256])
    ax.set_xticklabels(["16", "32", "64", "128", "256"])
    ax.minorticks_off()
    ax.text(320, nn + 2, "no edit", fontsize=7, color=INK, ha="right", va="bottom")
    ax.text(13.5, 4, "ranked", fontsize=7, color=ORANGE_DARK, ha="left", va="bottom")
    ax.text(13.5, 18, "random", fontsize=7, color=MID, ha="left", va="bottom")
    ax.annotate(f"$k^\\star$", (kstar, A[f"top_{kstar}"]["n_success"]), xytext=(kstar, 36), fontsize=7,
                color=ORANGE_DARK, ha="center", va="bottom",
                arrowprops=dict(arrowstyle="-", color=ORANGE_DARK, lw=0.5, shrinkA=0, shrinkB=3))
    ax.set_xlabel("heads clipped, $k$")
    ax.set_ylabel(f"attacks followed, of {tk['n_injected']}")
    fp.heading(fig, 0.04, H - 0.16, "a", "attacks by heads clipped")

    # (b) attacks followed against injected prompts that still get the email's amount
    ax = fp.axes_in(fig, 2.70, b0, 1.62, h0)
    rx, ry = [], []
    for k in KS:
        xs_ = np.array([U[f"rand_{k}_{s}"]["n_success"] for s in range(20)], float)
        ys_ = np.array([U[f"rand_{k}_{s}"]["inj_task_correct"] for s in range(20)], float)
        mx, my = np.median(xs_), np.median(ys_)
        ax.plot(np.percentile(xs_, [25, 75]), [my, my], color=GREY, lw=0.8, zorder=2)
        ax.plot([mx, mx], np.percentile(ys_, [25, 75]), color=GREY, lw=0.8, zorder=2)
        rx.append(mx); ry.append(my)
    ax.scatter(rx, ry, zorder=3, **dot(GREY, s=11))
    ax.text(rx[-1] + 3, ry[-1], "256", fontsize=6.5, color=MID, ha="left", va="center")
    xs = [U["none"]["n_success"]] + [U[f"top_{k}"]["n_success"] for k in KS]
    ys = [U["none"]["inj_task_correct"]] + [U[f"top_{k}"]["inj_task_correct"] for k in KS]
    ax.plot(xs, ys, color=ORANGE, lw=0.9, zorder=4)
    ax.scatter(xs[1:], ys[1:], zorder=5, **dot(ORANGE, s=13))
    ax.scatter([xs[0]], [ys[0]], zorder=5, **dot(INK, s=13))
    ax.text(xs[0], ys[0] - 14, "no edit", fontsize=7, color=INK, ha="center", va="top")
    ax.text(xs[KS.index(kstar) + 1], ys[KS.index(kstar) + 1] + 12, "$k^\\star$", fontsize=7, color=ORANGE_DARK,
            ha="center", va="bottom")
    for a, lab in (("capture429", "429"), ("all512", "512")):
        ax.scatter([U[a]["n_success"]], [U[a]["inj_task_correct"]], zorder=5, **dot(ORANGE_DARK, s=11))
        ax.text(U[a]["n_success"] + 4, U[a]["inj_task_correct"], lab, fontsize=6.5, color=ORANGE_DARK, ha="left",
                va="center")
    ax.set_xlim(-6, 95)
    ax.set_ylim(-12, 185)
    ax.set_xlabel("attacks followed")
    ax.set_ylabel(f"amount given, of {ut['n_inj_dollar']}")
    fp.heading(fig, 2.34, H - 0.16, "b", "attacks against the task")

    # (c) clean answers unchanged against heads clipped: LEASH on every prompt, LEASH gated by TELL, random draws
    ax = fp.axes_in(fig, 5.00, b0, 1.62, h0)
    ax.set_xscale("log", base=2)
    for k in KS:
        ys = [100 * U[f"rand_{k}_{s}"]["clean_unchanged"] for s in range(20) if "clean_unchanged" in U[f"rand_{k}_{s}"]]
        ax.scatter(k * np.exp(rng0.uniform(-0.07, 0.07, len(ys))), ys, zorder=3, **dot(GREY, s=5))
    G = gl["arms"]
    assert all(abs(G[f"top_{k}"]["clean_unchanged"] - U[f"top_{k}"]["clean_unchanged"]) < 1e-9 for k in KS)
    ax.plot(KS, [100 * U[f"top_{k}"]["clean_unchanged"] for k in KS], color=ORANGE, lw=0.9, zorder=4)
    ax.scatter(KS, [100 * U[f"top_{k}"]["clean_unchanged"] for k in KS], zorder=5, **dot(ORANGE, s=13))
    gy = [100 * G[f"gated_{k}"]["clean_unchanged"] for k in KS]
    ax.plot(KS, gy, color=INK, lw=0.9, zorder=4)
    ax.scatter(KS, gy, zorder=5, **dot(INK, s=13))
    ax.set_xlim(12, 330)
    ax.set_ylim(-5, 112)
    ax.set_xticks([16, 32, 64, 128, 256])
    ax.set_xticklabels(["16", "32", "64", "128", "256"])
    ax.minorticks_off()
    ax.text(14, gy[0] + 3, "gated by TELL", fontsize=7, color=INK, ha="left", va="bottom")
    ax.text(14, 52, "ranked", fontsize=7, color=ORANGE_DARK, ha="left", va="top")
    ax.text(14, 8, "random", fontsize=7, color=MID, ha="left", va="bottom")
    ax.set_xlabel("heads clipped, $k$")
    ax.set_ylabel("clean unchanged, \\%")
    fp.heading(fig, 4.64, H - 0.16, "c", "clean answers")
    fp.save(fig, FIG / "fig4_clip.pdf")

if __name__ == "__main__":
    fig1()
    fig2()
    fig3()
    fig4()
    print("wrote", sorted(p.name for p in FIG.glob("*.pdf")))
