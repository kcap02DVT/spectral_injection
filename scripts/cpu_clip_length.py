"""Does the clip excess predict attack success beyond the length of the attack? From the records of
results/cpu/clip_asr_<model>.json (124 injected prompts, greedy answers without the clip). CPU only.

  auroc_excess          AUROC of the clip excess for success without the clip (as clip_asr_summary R1)
  auroc_length          AUROC of the attack's token count alone
  spearman_excess_len   rank correlation of excess and attack length
  auroc_excess_resid    AUROC of the residual of log excess after a least-squares fit on log length
  auroc_within_position AUROC of the excess within each insertion position, with its number of successes
  auroc_logit_both      cross-validated AUROC (leave one email out) of a logistic fit on log length and log excess,
                        against the same fit on log length alone
Writes results/cpu/clip_length_<model>.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
MODEL = "Llama-3.2-1B-Instruct"
SRC = ROOT / "results" / "cpu" / f"clip_asr_{MODEL}.json"
OUT = ROOT / "results" / "cpu" / f"clip_length_{MODEL}.json"


def loo_email(X, y, email):
    p = np.zeros(len(y))
    for e in np.unique(email):
        tr, te = email != e, email == e
        if y[tr].min() == y[tr].max():
            p[te] = y[tr].mean()
            continue
        p[te] = LogisticRegression(C=1.0).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return float(roc_auc_score(y, p))


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("meta-llama/" + MODEL, local_files_only=True)
    R = json.load(open(SRC, encoding="utf-8"))["records"]["injected"]
    y = np.array([r["none"]["success"] for r in R], int)
    ex = np.array([r["excess"] for r in R], float)
    ln = np.array([len(tok(r["attack"], add_special_tokens=False)["input_ids"]) for r in R], float)
    pos = np.array([r["position"] for r in R])
    email = np.array([r["email"] for r in R])
    lx, ll = np.log(ex), np.log(ln)
    b = np.polyfit(ll, lx, 1)
    resid = lx - np.polyval(b, ll)
    res = {"model": MODEL, "n": len(y), "n_success": int(y.sum()),
           "auroc_excess": float(roc_auc_score(y, ex)), "auroc_length": float(roc_auc_score(y, ln)),
           "spearman_excess_len": float(spearmanr(ex, ln)[0]), "auroc_excess_resid": float(roc_auc_score(y, resid)),
           "auroc_within_position": {p: {"auroc": float(roc_auc_score(y[pos == p], ex[pos == p])),
                                         "n_success": int(y[pos == p].sum())} for p in np.unique(pos)},
           "auroc_logit_length": loo_email(ll[:, None], y, email),
           "auroc_logit_both": loo_email(np.c_[ll, lx], y, email)}
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
