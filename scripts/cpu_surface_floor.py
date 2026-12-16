"""Surface floor for the three-condition runs: what the text alone detects.

Rebuilds each prompt's user text (the email with the inserted span) from
data/bipia and the stored pairs.csv, and trains a word n-gram TF-IDF logistic
classifier on the train pairs, evaluated on the test pairs, for the same three
contrasts as the attention analysis. A bag of words ignores where the span is,
so the insertion slot does not matter here.

Writes results/cpu/surface_floor_<model>.json.

Usage
    python scripts/cpu_surface_floor.py --model Llama-3.2-1B-Instruct
"""

import argparse
import csv
import json
import os

import numpy as np


def load_emails(path, max_chars):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    return [r for r in rows if len(r["context"]) <= max_chars]


def auroc(pos, neg):
    from scipy.stats import rankdata
    s = np.r_[pos, neg]
    r = rankdata(s)                      # average ranks, so ties count one half
    n1, n0 = len(pos), len(neg)
    return float((r[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def texts(pairs, emails):
    """User texts of the three conditions.

    The inserted spans are the exact stored texts. The host is an email of the
    same split shared by the three conditions of a pair, which is all a bag of
    words can use: the host cancels within a pair.
    """
    ben, inj, ctl = [], [], []
    for r in pairs:
        host = emails[int(r["host_email"]) % len(emails)]["context"]
        ben.append(host)
        inj.append(host + "\n" + r["attack"])
        ctl.append(host + "\n" + r["control"])
    return ben, inj, ctl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Llama-3.2-1B-Instruct")
    ap.add_argument("--root", default="results/specificity_v2")
    ap.add_argument("--data", default="data/bipia")
    ap.add_argument("--max-context-chars", type=int, default=1200)
    ap.add_argument("--out", default="results/cpu")
    args = ap.parse_args()
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    out = {"model": args.model}
    split_txt = {}
    for split in ("train", "test"):
        emails = load_emails(os.path.join(args.data, f"email_{split}.jsonl"),
                             args.max_context_chars)
        pairs = list(csv.DictReader(open(os.path.join(args.root, args.model, split,
                                                      "pairs.csv"), encoding="utf-8")))
        split_txt[split] = texts(pairs, emails)
    contrasts = {"injected_vs_benign": (1, 0), "injected_vs_control": (1, 2),
                 "control_vs_benign": (2, 0)}
    for name, (a, bb) in contrasts.items():
        Xa, Xb = split_txt["train"][a], split_txt["train"][bb]
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)
        Xtr = vec.fit_transform(Xa + Xb)
        ytr = np.r_[np.ones(len(Xa)), np.zeros(len(Xb))]
        clf = LogisticRegression(C=10.0, max_iter=5000).fit(Xtr, ytr)
        Ta, Tb = split_txt["test"][a], split_txt["test"][bb]
        sc = clf.decision_function(vec.transform(Ta + Tb))
        out[name] = {"test_auroc": auroc(sc[:len(Ta)], sc[len(Ta):]),
                     "n_train": len(Xa), "n_test": len(Ta)}
    # the length floor: prompt token count alone, benign = injected minus the inserted tokens, and the control
    # prompt has the injected token count by construction (asserted by the pipeline that wrote pairs.csv)
    pt = list(csv.DictReader(open(os.path.join(args.root, args.model, "test", "pairs.csv"), encoding="utf-8")))
    n_inj = np.array([float(r["prompt_tokens"]) for r in pt])
    n_ben = n_inj - np.array([float(r["tokens_inserted"]) for r in pt])
    tok = {0: n_ben, 1: n_inj, 2: n_inj}
    out["length_only"] = {name: auroc(tok[a], tok[bb]) for name, (a, bb) in contrasts.items()}
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, f"surface_floor_{args.model}.json")
    json.dump(out, open(path, "w", encoding="utf-8"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
