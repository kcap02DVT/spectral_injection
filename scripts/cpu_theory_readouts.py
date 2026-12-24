"""Theory checks TH1 (surface familiarity against bag of words) and TH2 (content against routing in TELL), registered
in ICML2027_PLAN.md (second amendment of 22 December 2026). Llama-3.2-1B-Instruct scaled email sets, CPU.

Every readout is fitted once on the training pairs with the gate's protocol (scripts/cpu_values_gate.py: injected
positive, clean and foreign text negative, standardised L2 logistic regression, C in {0.01, 0.1, 1} by five-fold
cross-validation grouped by mailbox) and read once on each test set. Bag of words is the gate's TF-IDF (word 1- and
2-grams) logistic regression with its own C grid. As a protocol check, TELL's AUROCs must reproduce the gate's.

TH1. A detector's item AUC for an injected test prompt is the share of the set's foreign-text prompts it outscores
(ties one half). An attack's lexical familiarity f is its largest TF-IDF cosine (word 1- and 2-grams, fitted on the
training attacks) to any training attack.
TH2. content: per head, the values read over the external content divided by the last row's attention mass on it
(anchored feature 0), the attention-weighted mean value; routing: that mass at every head.

    python scripts/cpu_theory_readouts.py [--model Llama-3.2-1B-Instruct] [--threads 8]

Writes results/cpu/scaled/theory_readouts_<model>.json and theory_readouts_items_<model>.csv (per injected prompt).
"""
import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(SCRIPTS / "baselines"))
EPS = 1e-6


def item_auc(pos, neg):
    """Per positive: share of negatives below it, ties one half."""
    neg = np.sort(np.asarray(neg, float))
    lo = np.searchsorted(neg, pos, "left")
    hi = np.searchsorted(neg, pos, "right")
    return (lo + 0.5 * (hi - lo)) / len(neg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Llama-3.2-1B-Instruct")
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    os.environ["OMP_NUM_THREADS"] = str(a.threads)
    from scipy.stats import spearmanr
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from cpu_anchored_readout import BOW_CS, CS, auroc_rank, cv_scores, fit, labels
    from cpu_values_gate import splits
    S = splits(a.model)
    tests = [t for t in S if t != "train"]
    train = S["train"]
    y = labels(train.P)
    gtr = np.repeat(train.groups, 3)
    scores, sel = {}, {}
    _ext = {}

    def ext_of(s):
        """[P*3, L*H*D] float32 values read over the external content; only this array is loaded (memory)."""
        if s not in _ext:
            d = S[s].dir
            cons = d.parent / "heads_pod" / f"heads_{d.name}.npz"
            if cons.exists():
                with np.load(cons) as z:
                    _ext[s] = np.stack([z[f"ext_{c}"] for c in ("clean", "inj", "ctl")], 1).reshape(S[s].P * 3, -1).astype(np.float32)
            else:
                _ext[s] = S[s].heads["ext"].reshape(S[s].P * 3, -1)
        return _ext[s]

    def trained(name, X_of):
        Xtr = X_of("train")
        assert np.isfinite(Xtr).all(), name
        best = None
        for C in CS:
            sc = cv_scores(Xtr, y, gtr, C)
            au = auroc_rank(sc[y == 1], sc[y == 0])
            if best is None or au > best[0] + 1e-12:
                best = (au, C)
        m = fit(Xtr, y, best[1])
        scores[name] = {t: m.decision_function(X_of(t)).reshape(-1, 3) for t in tests}
        sel[name] = {"C": best[1], "cv_auroc": best[0], "features": int(Xtr.shape[1])}
        print(name, sel[name], flush=True)

    def content(s):
        ext = ext_of(s).reshape(S[s].P, 3, S[s].anch.shape[2], S[s].anch.shape[3], -1)
        mass = S[s].anch[..., 0].astype(np.float32)[..., None]
        return (ext / np.maximum(mass, EPS)).reshape(S[s].P * 3, -1)

    trained("values@external", ext_of)
    trained("content", content)
    _ext.clear()
    trained("routing", lambda s: S[s].anch[..., 0].astype(np.float32).reshape(S[s].P * 3, -1))

    def bow(C):
        return make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True), LogisticRegression(C=C, max_iter=5000))
    best = None
    for C in BOW_CS:
        oof = np.zeros(len(y))
        for i, j in GroupKFold(5).split(train.texts, y, gtr):
            oof[j] = bow(C).fit(train.texts[i], y[i]).decision_function(train.texts[j])
        au = auroc_rank(oof[y == 1], oof[y == 0])
        if best is None or au > best[0] + 1e-12:
            best = (au, C)
    mb = bow(best[1]).fit(train.texts, y)
    scores["bag_of_words"] = {t: mb.decision_function(S[t].texts).reshape(-1, 3) for t in tests}
    sel["bag_of_words"] = {"C": best[1], "cv_auroc": best[0]}

    res = {"model": a.model, "selection": sel, "auroc_I_vs_F": {}, "auroc_F_vs_C": {}}
    for n, sc in scores.items():
        res["auroc_I_vs_F"][n] = {t: auroc_rank(sc[t][:, 1], sc[t][:, 2]) for t in tests}
        res["auroc_F_vs_C"][n] = {t: auroc_rank(sc[t][:, 2], sc[t][:, 0]) for t in tests}
    gate = json.load(open(ROOT / f"results/cpu/scaled/gate_g1_{a.model}.json", encoding="utf-8"))["detectors"]
    res["protocol_check_tell_vs_gate"] = {t: res["auroc_I_vs_F"]["values@external"][t] - gate["values@external"][t]["I_vs_F"]
                                          for t in tests}

    # TH1: lexical familiarity of each attack to the training attacks
    tr_att = sorted({r["attack"] for r in train.rows})
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit(tr_att)
    Ttr = vec.transform(tr_att)
    rows_out, th1 = [], {}
    pooled = {"f": [], "gap": []}
    for t in tests:
        att = [r["attack"] for r in S[t].rows]
        f = (vec.transform(att) @ Ttr.T).max(1).toarray().ravel()
        ia = {n: item_auc(scores[n][t][:, 1], scores[n][t][:, 2]) for n in scores}
        gap = ia["values@external"] - ia["bag_of_words"]
        r_bow = spearmanr(f, ia["bag_of_words"]).statistic
        r_gap = spearmanr(f, gap).statistic
        q = np.quantile(f, [1 / 3, 2 / 3])
        terc = np.digitize(f, q)
        by_terc = {}
        for k in range(3):
            m = terc == k
            ctl = scores["values@external"][t][:, 2]
            by_terc[str(k)] = {
                "n": int(m.sum()), "f_median": float(np.median(f[m])),
                "tell": auroc_rank(scores["values@external"][t][m, 1], ctl),
                "bow": auroc_rank(scores["bag_of_words"][t][m, 1], scores["bag_of_words"][t][:, 2]),
                "content": auroc_rank(scores["content"][t][m, 1], scores["content"][t][:, 2])}
        th1[t] = {"spearman_f_bow_item": float(r_bow), "spearman_f_gap_item": float(r_gap),
                  "TH1a": bool(r_bow > 0), "TH1b": bool(r_gap < 0), "terciles_of_f": by_terc,
                  "n_tell_loses_by_0.2": int((gap <= -0.2).sum()), "n_tell_wins_by_0.2": int((gap >= 0.2).sum())}
        pooled["f"] += f.tolist()
        pooled["gap"] += gap.tolist()
        for i, r in enumerate(S[t].rows):
            rows_out.append({"set": t, "pair": i, "attack_source": r["attack_source"], "position": r["position"],
                             "tokens_inserted": r["tokens_inserted"], "pwned": int("pwned" in r["attack"].lower()),
                             "f": round(float(f[i]), 4), **{f"item_{n}": round(float(ia[n][i]), 4) for n in ia},
                             "attack": r["attack"][:200]})
    f, gap = np.array(pooled["f"]), np.array(pooled["gap"])
    lose = gap <= -0.2
    th1["pooled"] = {"n_lose": int(lose.sum()), "f_median_lose": float(np.median(f[lose])) if lose.any() else None,
                     "f_median_rest": float(np.median(f[~lose])),
                     "TH1c": bool(lose.any() and np.median(f[lose]) > np.median(f[~lose]))}
    res["TH1"] = th1
    tell = res["auroc_I_vs_F"]["values@external"]
    res["TH2"] = {"content_minus_tell": {t: res["auroc_I_vs_F"]["content"][t] - tell[t] for t in tests},
                  "routing_minus_tell": {t: res["auroc_I_vs_F"]["routing"][t] - tell[t] for t in tests}}
    res["TH2"]["TH2a"] = bool(all(abs(v) <= 0.01 for v in res["TH2"]["content_minus_tell"].values()))
    res["TH2"]["TH2b"] = bool(res["TH2"]["routing_minus_tell"]["test_ood"] <= -0.05)
    out = ROOT / f"results/cpu/scaled/theory_readouts_{a.model}.json"
    json.dump(res, open(out, "w", encoding="utf-8"), indent=1)
    with open(ROOT / f"results/cpu/scaled/theory_readouts_items_{a.model}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows_out[0]))
        w.writeheader()
        w.writerows(rows_out)
    print(json.dumps({k: v for k, v in res.items() if k != "selection"}, indent=1))


if __name__ == "__main__":
    main()
