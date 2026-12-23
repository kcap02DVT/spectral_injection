"""Testable implication of re-read sufficiency (Y independent of REST given TELL; and of resid given TELL), TRAIN only.

PCA (label-free, all 3,054 train rows) of standardised TELL (T), REST (R), resid@all (Q) via their kernels; top-k scores.
On injected vs foreign rows: in-sample Mahalanobis D^2 and Rao's F test for additional information (unpaired), the
paired (one-sample Hotelling on within-pair differences) version, and OOF LDA AUROCs (GroupKFold 5 by host).
"""
import os, json
import numpy as np
import pandas as pd
from scipy.stats import f as fdist
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
R = "C:/Users/valno/Dev/spectral_injection/results/scaled/Llama-3.2-1B-Instruct"
df = pd.read_csv(R + "/train/pairs.csv", keep_default_na=False)
P = len(df)
L, HD = 16, 2048


def kern(get):
    K = np.zeros((3 * P, 3 * P))
    for l in range(L):
        X = get(l).astype(np.float64)
        mu, sd = X.mean(0), X.std(0)
        keep = sd > 1e-8 * (np.abs(mu) + 1)
        Z = (X[:, keep] - mu[keep]) / sd[keep]
        K += Z @ Z.T
    return K


z = np.load(R + "/heads_pod/heads_train.npz")
ext = np.stack([z[f"ext_{c}"].reshape(P, L, HD) for c in ("clean", "inj", "ctl")], 1).reshape(3 * P, L, HD)
allo = np.stack([z[f"all_{c}"].reshape(P, L, HD) for c in ("clean", "inj", "ctl")], 1).reshape(3 * P, L, HD)
del z
KT = kern(lambda l: ext[:, l])
KR = kern(lambda l: allo[:, l].astype(np.float32) - ext[:, l].astype(np.float32))
del allo, ext
hid = np.load(R + "/train/extra.npz")["hid"].reshape(3 * P, 17, HD)
KQ = kern(lambda l: hid[:, l + 1])
del hid


def pcs(K, k):
    n = K.shape[0]
    H = np.eye(n) - 1.0 / n
    Kc = H @ K @ H
    w, U = np.linalg.eigh(Kc)
    idx = np.argsort(w)[::-1][:k]
    return U[:, idx] * np.sqrt(np.maximum(w[idx], 0))


cond = np.tile(np.arange(3), P)
I, F = np.where(cond == 1)[0], np.where(cond == 2)[0]
grp = df["host_email"].astype(str).to_numpy()


def D2(X1, X0):
    n1, n0 = len(X1), len(X0)
    d = X1.mean(0) - X0.mean(0)
    S = ((X1 - X1.mean(0)).T @ (X1 - X1.mean(0)) + (X0 - X0.mean(0)).T @ (X0 - X0.mean(0))) / (n1 + n0 - 2)
    return float(d @ np.linalg.solve(S, d))


def rao(XT1, XT0, XA1, XA0):
    n1, n0 = len(XT1), len(XT0)
    N, p, q = n1 + n0, XT1.shape[1], XA1.shape[1]
    c = n1 * n0 / N
    dp = D2(XT1, XT0)
    dpq = D2(np.c_[XT1, XA1], np.c_[XT0, XA0])
    Fs = (N - p - q - 1) / q * c * (dpq - dp) / ((N - 2) + c * dp)
    return dp, dpq, Fs, float(fdist.sf(Fs, q, N - p - q - 1))


def paired(DT, DA):
    def T2(D):
        n = len(D)
        m = D.mean(0)
        S = np.cov(D.T)
        return n * float(m @ np.linalg.solve(S, m))
    n, p, q = len(DT), DT.shape[1], DA.shape[1]
    tp, tpq = T2(DT), T2(np.c_[DT, DA])
    Fs = (n - p - q) / q * (tpq - tp) / (n - 1 + tp)
    return tp, tpq, Fs, float(fdist.sf(Fs, q, n - p - q))


def oof_auc(X):
    Xi, Xf = X[I], X[F]
    XX = np.r_[Xi, Xf]
    y = np.r_[np.ones(P), np.zeros(P)]
    g = np.r_[grp, grp]
    s = np.zeros(2 * P)
    for a, b in GroupKFold(5).split(XX, y, g):
        m = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(XX[a], y[a])
        s[b] = m.decision_function(XX[b])
    return float(roc_auc_score(y, s))


PT, PR, PQ = pcs(KT, 200), pcs(KR, 200), pcs(KQ, 200)
del KT, KR, KQ
out = {}
for k in (50, 100, 200):
    T, Rr, Q = PT[:, :k], PR[:, :k], PQ[:, :k]
    rec = {}
    for nm, A in (("REST", Rr), ("resid", Q)):
        dp, dpq, Fs, pv = rao(T[I], T[F], A[I], A[F])
        tp, tpq, Fp, pvp = paired(T[I] - T[F], A[I] - A[F])
        rec[nm] = {"D2_T": round(dp, 2), "D2_T_plus": round(dpq, 2), "rao_F": round(Fs, 2), "rao_p": pv,
                   "paired_T2_T": round(tp, 1), "paired_T2_T_plus": round(tpq, 1), "paired_F": round(Fp, 2),
                   "paired_p": pvp, "oof_auc_T": oof_auc(T), "oof_auc_A": oof_auc(A),
                   "oof_auc_T_plus_A": oof_auc(np.c_[T, A])}
        print(k, nm, {a: (round(b, 4) if isinstance(b, float) else b) for a, b in rec[nm].items()}, flush=True)
    out[k] = rec
json.dump(out, open(HERE + "/res/rao.json", "w"), indent=1)
