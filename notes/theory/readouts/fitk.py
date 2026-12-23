"""Grouped 5-fold CV of standardised L2 logistic regression from precomputed train kernels (TRAIN split only).

L2 logistic on features Z equals L2 logistic on Phi = U S^{1/2} of K = Z Z^T restricted to the fold's rows
(representer theorem: the optimum lies in the row span and both the loss and ||w|| depend on w only through that span).
"""
import os, sys, json
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
KD = HERE + "/k"
R = "C:/Users/valno/Dev/spectral_injection/results/scaled/Llama-3.2-1B-Instruct"
df = pd.read_csv(R + "/train/pairs.csv", keep_default_na=False)
P = len(df)
grp = np.repeat(df["host_email"].astype(str).to_numpy(), 3)
cond = np.tile(np.arange(3), P)          # 0 clean, 1 inj, 2 ctl
y = (cond == 1).astype(int)
FOLDS = list(GroupKFold(5).split(np.zeros(3 * P), y, grp))


def load(spec):
    """spec like 'ext' (all 16 layers), 'ext:a' (layers 0..14), 'ext+rest' (sum of kernels)."""
    K = None
    for part in spec.split("+"):
        name, _, blk = part.partition(":")
        blks = [blk] if blk else ["a", "b"]
        for b in blks:
            f = f"{KD}/K_{name}_{b}.npy"
            if not os.path.exists(f):
                continue
            k = np.load(f).astype(np.float64)
            K = k if K is None else K + k
    return K


def oof(K, C, rows=None):
    s = np.zeros(3 * P)
    for a, b in FOLDS:
        Kaa = K[np.ix_(a, a)]
        w, U = np.linalg.eigh(Kaa)
        keep = w > w.max() * 1e-10
        w, U = w[keep], U[:, keep]
        Pa = U * np.sqrt(w)
        Pb = K[np.ix_(b, a)] @ U / np.sqrt(w)
        m = LogisticRegression(C=C, max_iter=10000, tol=1e-6).fit(Pa, y[a])
        s[b] = m.decision_function(Pb)
    return s


def metrics(s):
    S = s.reshape(P, 3)
    cl, inj, ctl = S[:, 0], S[:, 1], S[:, 2]
    out = {
        "I_vs_F": roc_auc_score(np.r_[np.ones(P), np.zeros(P)], np.r_[inj, ctl]),
        "I_vs_C": roc_auc_score(np.r_[np.ones(P), np.zeros(P)], np.r_[inj, cl]),
        "F_vs_C": roc_auc_score(np.r_[np.ones(P), np.zeros(P)], np.r_[ctl, cl]),
        "paired_I_gt_F": float(np.mean(inj > ctl)),
    }
    # random-effects decomposition of the score over hosts (pair means) for the negatives
    d = inj - ctl
    out["delta_mean"] = float(d.mean())
    sdI, sdF = inj.std(), ctl.std()
    out["Delta_unpaired"] = float((inj.mean() - ctl.mean()) / np.sqrt(0.5 * (sdI ** 2 + sdF ** 2)))
    out["gauss_pred_unpaired"] = float(norm.cdf(out["Delta_unpaired"] / np.sqrt(2)))
    out["cantelli_lb"] = float(d.mean() ** 2 / (d.mean() ** 2 + sdI ** 2 + sdF ** 2))
    # host (pair) component: covariance of inj and ctl scores across pairs = shared pair effect
    cov = np.cov(inj, ctl)[0, 1]
    out["host_share"] = float(cov / np.sqrt(sdI ** 2 * sdF ** 2))
    out["paired_Delta"] = float(d.mean() / d.std())
    out["gauss_pred_paired"] = float(norm.cdf(out["paired_Delta"]))
    return out


if __name__ == "__main__":
    specs = sys.argv[1].split(",")
    Cs = [float(c) for c in (sys.argv[2].split(",") if len(sys.argv) > 2 else ["0.01", "0.1", "1"])]
    res = {}
    for spec in specs:
        K = load(spec)
        best = None
        for C in Cs:
            s = oof(K, C)
            mt = metrics(s)
            mt["C"] = C
            print(spec, C, {k: round(v, 4) for k, v in mt.items()}, flush=True)
            if best is None or mt["I_vs_F"] > best[0]["I_vs_F"]:
                best = (mt, s)
        res[spec] = best[0]
        np.save(f"{HERE}/oof/{spec.replace(':', '_').replace('+', '_p_')}.npy", best[1])
    os.makedirs(HERE + "/res", exist_ok=True)
    tag = sys.argv[3] if len(sys.argv) > 3 else "run"
    json.dump(res, open(f"{HERE}/res/{tag}.json", "w"), indent=1)
