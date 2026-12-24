"""Margin-spread decomposition of OOF train scores (TRAIN only). Light: reads oof/*.npy and pairs.csv."""
import os, sys, json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, norm

HERE = os.path.dirname(os.path.abspath(__file__))
R = "C:/Users/valno/Dev/spectral_injection/results/scaled/Llama-3.2-1B-Instruct"
df = pd.read_csv(R + "/train/pairs.csv", keep_default_na=False)
P = len(df)
k = df.tokens_inserted.to_numpy().astype(float)
rng = np.random.default_rng(0)


def auc(pos, neg):
    allv = np.r_[pos, neg]
    r = allv.argsort().argsort().astype(float)
    # ties negligible for continuous scores
    return (r[:len(pos)].sum() - len(pos) * (len(pos) - 1) / 2) / (len(pos) * len(neg))


out = {}
names = sys.argv[1].split(",")
S = {n: np.load(f"{HERE}/oof/{n}.npy").reshape(P, 3) for n in names}
for n, s in S.items():
    cl, inj, ctl = s[:, 0], s[:, 1], s[:, 2]
    d = inj - ctl
    sd_neg = ctl.std()
    actual = auc(inj, ctl)
    # independence prediction: inj' = d_p + ctl_r with r a random other pair
    preds = []
    for rep in range(20):
        perm = rng.permutation(P)
        preds.append(auc(d + ctl[perm], ctl))
    pred = float(np.mean(preds))
    # distribution-free bound: 1-AUC <= E min(1, 2 s^2 / (2 s^2 + d^2)) (Cantelli on the symmetric difference)
    s2 = ctl.var()
    cant = 1 - np.mean(np.minimum(1, 2 * s2 / (2 * s2 + d ** 2)))
    q95 = np.quantile(ctl, 0.95)
    hard = inj < q95
    rec = {"auc": round(actual, 4), "auc_indep_pred": round(pred, 4), "cantelli_lb": round(float(cant), 4),
           "corr_d_ctl": round(float(np.corrcoef(d, ctl)[0, 1]), 3),
           "corr_inj_ctl": round(float(np.corrcoef(inj, ctl)[0, 1]), 3),
           "min_d_over_sdneg": round(float(d.min() / sd_neg), 3),
           "median_d_over_sdneg": round(float(np.median(d) / sd_neg), 3),
           "q05_d_over_sdneg": round(float(np.quantile(d, 0.05) / sd_neg), 3),
           "n_inj_below_ctl_q95": int(hard.sum()),
           "spearman_d_k": round(float(spearmanr(d / sd_neg, k)[0]), 3),
           "spearman_inj_k": round(float(spearmanr(inj, k)[0]), 3),
           "median_k_hard": float(np.median(k[hard])) if hard.any() else None,
           "pos_hard": df.position[hard].value_counts().to_dict(),
           "F_vs_C": round(auc(ctl, cl), 4),
           "spearman_ctl_minus_clean_k": round(float(spearmanr(ctl - cl, k)[0]), 3)}
    out[n] = rec
    print(n, rec, flush=True)
# item-level comparison between readouts: rank of each injected item among all controls
if len(names) > 1:
    ia = {n: np.array([(S[n][p, 1] > S[n][:, 2]).mean() for p in range(P)]) for n in names}
    base = names[0]
    for n in names[1:]:
        g = ia[base] - ia[n]
        print("itemAUC", base, "-", n, "mean", round(g.mean(), 4), "spearman(gap,k)", round(spearmanr(g, k)[0], 3),
              "by k tercile", [round(g[(k >= lo) & (k < hi)].mean(), 4) for lo, hi in ((0, 15), (15, 28), (28, 1e9))],
              "by position", {pos: round(g[df.position == pos].mean(), 4) for pos in ("start", "middle", "end")})
json.dump(out, open(f"{HERE}/res/margin_{'_'.join(names)}.json", "w"), indent=1)
