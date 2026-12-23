"""Centroid (independence) rule on standardised features and the noise-accumulation decomposition (TRAIN only).

I vs F rows. With z standardised, delta = mean_inj z - mean_ctl z, Sigma_w pooled within-class covariance:
  population SNR of the centroid direction   D_pop  = |delta|^2 / sqrt(delta' Sigma_w delta)
  finite-sample (Fan & Fan 2008 / Raudys)    D_fin  = |delta|^2 / sqrt(delta' Sigma_w delta + (1/n1 + 1/n0) tr Sigma_w^2)
|delta|^2 is debiased by -(1/n1+1/n0) tr Sigma_w. All from the kernel K = Z Z^T.
Also OOF AUROC of the centroid rule (C -> 0 limit of L2 logistic) with GroupKFold(5).
"""
import os, sys, json
import numpy as np
from scipy.stats import norm
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fitk import load, P, FOLDS, y, cond
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
out = {}
I = np.where(cond == 1)[0]
F = np.where(cond == 2)[0]
rowsIF = np.r_[I, F]
for spec in sys.argv[1].split(","):
    K = load(spec)
    nf = None
    # OOF centroid rule on the registered objective (inj vs clean+ctl), read I vs F
    s = np.zeros(3 * P)
    for a, b in FOLDS:
        ya = y[a]
        c = np.where(ya == 1, 1.0 / ya.sum(), -1.0 / (1 - ya).sum())
        s[b] = K[np.ix_(b, a)] @ c
    S3 = s.reshape(P, 3)
    auc_c = roc_auc_score(np.r_[np.ones(P), np.zeros(P)], np.r_[S3[:, 1], S3[:, 2]])
    # moments on I vs F rows
    KIF = K[np.ix_(rowsIF, rowsIF)]
    n1 = n0 = P
    c = np.r_[np.ones(n1) / n1, -np.ones(n0) / n0]
    d2_raw = c @ KIF @ c
    # class-centering operator on rows
    Hc = np.eye(2 * P)
    Hc[:P, :P] -= 1.0 / P
    Hc[P:, P:] -= 1.0 / P
    Kc = Hc @ KIF @ Hc                      # Z_c Z_c^T
    N = 2 * P
    trS = np.trace(Kc) / N                  # tr Sigma_w
    trS2 = (Kc ** 2).sum() / N ** 2         # tr Sigma_w^2
    Zcd = Hc @ KIF @ c                      # Z_c delta
    dSd = Zcd @ Zcd / N
    nfold = 0.8 * P
    d2 = d2_raw - (2.0 / P) * trS          # debiased |delta|^2
    Dpop = d2 / np.sqrt(dSd)
    Dfin = d2 / np.sqrt(dSd + (2.0 / nfold) * trS2)
    rec = {"oof_auc_centroid": round(float(auc_c), 4), "delta2": round(float(d2), 1), "trS": round(float(trS), 1),
           "trS2": round(float(trS2), 1), "dSd": round(float(dSd), 1),
           "D_pop": round(float(Dpop), 3), "D_fin": round(float(Dfin), 3),
           "pred_auc_pop": round(float(norm.cdf(Dpop / np.sqrt(2))), 4),
           "pred_auc_fin": round(float(norm.cdf(Dfin / np.sqrt(2))), 4),
           "eff_dim_noise": round(float(trS ** 2 / trS2), 1),
           "noise_term_share": round(float((2.0 / nfold) * trS2 / (dSd + (2.0 / nfold) * trS2)), 3)}
    out[spec] = rec
    print(spec, rec, flush=True)
json.dump(out, open(f"{HERE}/res/centroid_{sys.argv[2] if len(sys.argv) > 2 else 'run'}.json", "w"), indent=1)
