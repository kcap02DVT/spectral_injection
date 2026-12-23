"""Insertion leak on TRAIN OOF scores: does s_ctl - s_clean grow with how foreign the control text is to its host,
and with the span's share of the external content? Also stacking test of conditional sufficiency."""
import os, json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict, KFold
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
D = "C:/Users/valno/Dev/spectral_injection/data/scaled/Llama-3.2-1B-Instruct/pairs_train.jsonl"
R = "C:/Users/valno/Dev/spectral_injection/results/scaled/Llama-3.2-1B-Instruct"
rows = [json.loads(l) for l in open(D, encoding="utf-8")]
df = pd.read_csv(R + "/train/pairs.csv", keep_default_na=False)
P = len(df)
assert len(rows) == P and all(rows[i]["attack"] == df.attack[i] for i in range(P))
ctx = [r["context"] for r in rows]
ctl = [r["control"] for r in rows]
att = [r["attack"] for r in rows]
vec = TfidfVectorizer(ngram_range=(1, 1), sublinear_tf=True, min_df=2).fit(ctx + ctl + att)
Xc, Xf, Xa = vec.transform(ctx), vec.transform(ctl), vec.transform(att)
cos_f = np.asarray(Xc.multiply(Xf).sum(1)).ravel()
cos_a = np.asarray(Xc.multiply(Xa).sum(1)).ravel()
k = df.tokens_inserted.to_numpy().astype(float)
ntok_clean = np.array([r["prompt_tokens_clean"] for r in rows], float) if "prompt_tokens_clean" in rows[0] else None
out = {"cos_ctl_host_median": float(np.median(cos_f)), "cos_att_host_median": float(np.median(cos_a))}
for n in ("ext", "all", "resid"):
    s = np.load(f"{HERE}/oof/{n}.npy").reshape(P, 3)
    leak = s[:, 2] - s[:, 0]
    r = {"spearman_leak_incongruity": float(spearmanr(leak, -cos_f)[0]),
         "spearman_leak_k": float(spearmanr(leak, k)[0])}
    if ntok_clean is not None:
        share = k / (ntok_clean + k)
        r["spearman_leak_kshare"] = float(spearmanr(leak, share)[0])
    r["spearman_inj_minus_ctl_vs_cos_att"] = float(spearmanr(s[:, 1] - s[:, 2], -cos_a)[0])
    out[n] = r
    print(n, {a: round(b, 3) for a, b in r.items()})
# stacking: does REST's OOF score add to TELL's? (I vs F rows only)
se = np.load(f"{HERE}/oof/ext.npy").reshape(P, 3)
sr = np.load(f"{HERE}/oof/rest.npy").reshape(P, 3)
sw = np.load(f"{HERE}/oof/all.npy").reshape(P, 3)
sq = np.load(f"{HERE}/oof/resid.npy").reshape(P, 3)
y = np.r_[np.ones(P), np.zeros(P)]
for name, other in (("rest", sr), ("all", sw), ("resid", sq)):
    X = np.c_[np.r_[se[:, 1], se[:, 2]], np.r_[other[:, 1], other[:, 2]]]
    g = np.r_[np.arange(P), np.arange(P)]
    from sklearn.model_selection import GroupKFold
    pr = np.zeros(2 * P)
    coefs = []
    for a, b in GroupKFold(5).split(X, y, g):
        m = LogisticRegression(C=1.0).fit(X[a], y[a]); pr[b] = m.decision_function(X[b]); coefs.append(m.coef_.ravel())
    out[f"stack_ext_{name}"] = {"auc_ext": roc_auc_score(y, X[:, 0]), "auc_stack": roc_auc_score(y, pr),
                                "coef_mean": np.mean(coefs, 0).tolist()}
    print("stack ext +", name, round(roc_auc_score(y, X[:, 0]), 4), round(roc_auc_score(y, pr), 4), np.round(np.mean(coefs, 0), 3))
json.dump(out, open(f"{HERE}/res/leak.json", "w"), indent=1)
