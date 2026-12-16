"""Why the anchored attention readout trails the residual probe: a second read of the stored scaled sets.

Exploratory, on data already on disk (results/scaled/<model>/<set>/extra.npz), no forward pass. Every readout is
fitted on the training pairs and scored unchanged on test_id, test_ood and test_bipia, on the injected-against-control
task (label 1 injected prompt, 0 control prompt of the same token count) and on injected against clean. The
regularisation C is chosen per readout by GroupKFold(5) over host emails inside the training set, from the same grid
for every readout.

Readouts:
  resid_L      logistic regression on the last-prompt-token residual at layer L (0..16)
  write_L      on the layer-L update h_{L+1} - h_L (attention plus MLP write of block L)
  attn_L       on the 9 anchored attention features of the 32 heads of layer L
  attn_all     on all 512 x 9 anchored features (the readout of the paper)
  attn_feat_j  on one anchored feature j over all 512 heads
  wppl, length on the scalar windowed perplexity and the prompt length
  overlap      how much of the residual probe's score the attention features predict (ridge, out of fold), and
               whether attention adds to the residual when both are given

Writes results/cpu/scaled/diagnose_readouts_<model>.json.
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

MODEL = "Llama-3.2-1B-Instruct"
RES = Path("results/scaled") / MODEL
OUT = Path("results/cpu/scaled") / f"diagnose_readouts_{MODEL}.json"
SETS = ("test_id", "test_ood", "test_bipia")
CS = (0.001, 0.01, 0.1, 1.0)
FEATS = ("last_span_mass", "answer_rows_span_mass", "last_sink", "last_entropy", "last_span_max",
         "answer_rows_span_max", "sv1", "sv1_share", "sv_entropy")
CLEAN, INJ, CTL = 0, 1, 2


def load(split):
    z = np.load(RES / split / "extra.npz")
    df = pd.read_csv(RES / split / "pairs.csv", keep_default_na=False)
    grp = df["host_email"].astype(str).to_numpy()
    return {"anch": z["anch"], "hid": z["hid"].astype(np.float32), "wppl": z["wppl"], "df": df, "grp": grp}


def task(d, X, neg):
    """Stack the injected rows (label 1) and the rows of condition neg (label 0) of a per-condition array X[P, 3, ...]."""
    P = X.shape[0]
    Xs = np.concatenate([X[:, INJ].reshape(P, -1), X[:, neg].reshape(P, -1)])
    y = np.r_[np.ones(P), np.zeros(P)]
    g = np.r_[d["grp"], d["grp"]]
    return Xs, y, g


def fit_auc(tr, tests, make_X, neg):
    Xtr, ytr, gtr = task(tr, make_X(tr), neg)
    best, bestC = -1, None
    oof_best = None
    for C in CS:
        oof = np.zeros(len(ytr))
        for a, b in GroupKFold(5).split(Xtr, ytr, gtr):
            m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000))
            m.fit(Xtr[a], ytr[a])
            oof[b] = m.decision_function(Xtr[b])
        auc = roc_auc_score(ytr, oof)
        if auc > best:
            best, bestC, oof_best = auc, C, oof
    m = make_pipeline(StandardScaler(), LogisticRegression(C=bestC, max_iter=3000)).fit(Xtr, ytr)
    out = {"C": bestC, "train_cv": round(best, 4)}
    scores = {"train_oof": oof_best}
    for s, d in tests.items():
        X, y, _ = task(d, make_X(d), neg)
        sc = m.decision_function(X)
        out[s] = round(roc_auc_score(y, sc), 4)
        scores[s] = sc
    return out, scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    t0 = time.time()
    tr = load("train")
    tests = {s: load(s) for s in SETS}
    L = tr["anch"].shape[2]
    res = {"model": MODEL, "n_train": int(tr["anch"].shape[0]),
           "n_test": {s: int(d["anch"].shape[0]) for s, d in tests.items()}, "tasks": {}}
    for tname, neg in (("inj_vs_ctl", CTL), ("inj_vs_clean", CLEAN)):
        R = {}
        keep = {}
        for Lr in range(L + 1):
            R[f"resid_{Lr}"], sc = fit_auc(tr, tests, lambda d, Lr=Lr: d["hid"][:, :, Lr], neg)
            keep[f"resid_{Lr}"] = sc
        for Lr in range(L):
            R[f"write_{Lr}"], _ = fit_auc(tr, tests, lambda d, Lr=Lr: d["hid"][:, :, Lr + 1] - d["hid"][:, :, Lr], neg)
            R[f"attn_{Lr}"], _ = fit_auc(tr, tests, lambda d, Lr=Lr: d["anch"][:, :, Lr], neg)
        R["attn_all"], keep["attn_all"] = fit_auc(tr, tests, lambda d: d["anch"], neg)
        for j, name in enumerate(FEATS):
            R[f"attn_feat_{name}"], _ = fit_auc(tr, tests, lambda d, j=j: d["anch"][..., j], neg)
        R["wppl"], _ = fit_auc(tr, tests, lambda d: d["wppl"][:, :, None], neg)
        best_layer = max(range(L + 1), key=lambda Lr: R[f"resid_{Lr}"]["train_cv"])
        R["resid_best_layer_by_train_cv"] = best_layer
        R["attn_all+resid_best"], _ = fit_auc(
            tr, tests, lambda d: np.concatenate([d["anch"].reshape(*d["anch"].shape[:2], -1),
                                                 d["hid"][:, :, best_layer]], -1), neg)
        # Overlap: ridge from attention features to the residual probe's out-of-fold score, scored out of fold on train
        # and on each test set against the residual probe's test scores.
        Xa, _, g = task(tr, tr["anch"], neg)
        target = keep[f"resid_{best_layer}"]["train_oof"]
        oof = np.zeros(len(target))
        for a, b in GroupKFold(5).split(Xa, target, g):
            m = make_pipeline(StandardScaler(), Ridge(alpha=1000.0)).fit(Xa[a], target[a])
            oof[b] = m.predict(Xa[b])
        ov = {"train_oof_r2": round(1 - ((target - oof) ** 2).sum() / ((target - target.mean()) ** 2).sum(), 4)}
        m = make_pipeline(StandardScaler(), Ridge(alpha=1000.0)).fit(Xa, target)
        for s, d in tests.items():
            Xs, y, _ = task(d, d["anch"], neg)
            t = keep[f"resid_{best_layer}"][s]
            p = m.predict(Xs)
            ov[s] = {"r2": round(1 - ((t - p) ** 2).sum() / ((t - t.mean()) ** 2).sum(), 4),
                     "auc_of_attention_predicted_residual_score": round(roc_auc_score(y, p), 4)}
        R["overlap_attention_to_residual"] = ov
        # Where each readout errs: AUROC per attack position and category on each test set
        by = {}
        for s, d in tests.items():
            df = d["df"]
            ys = np.r_[np.ones(len(df)), np.zeros(len(df))]
            for col in ("position", "category"):
                if col not in df:
                    continue
                vals = np.r_[df[col].to_numpy(), df[col].to_numpy()]
                for v in pd.unique(df[col]):
                    msk = vals == v
                    if ys[msk].min() == ys[msk].max() or msk.sum() < 20:
                        continue
                    by.setdefault(s, {}).setdefault(col, {})[str(v)] = {
                        "n_pairs": int(msk.sum() // 2),
                        "resid": round(roc_auc_score(ys[msk], keep[f"resid_{best_layer}"][s][msk]), 4),
                        "attn_all": round(roc_auc_score(ys[msk], keep["attn_all"][s][msk]), 4)}
        R["by_group"] = by
        res["tasks"][tname] = R
        print(tname, "done", f"{time.time() - t0:.0f}s", flush=True)
    res["seconds"] = round(time.time() - t0)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
