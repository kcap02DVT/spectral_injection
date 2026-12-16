"""The non-spectral rows of Table 2 on the scaled pair sets, from the stored per-prompt arrays.

Reads results/scaled/<model>/<set>/extra.npz and pairs.csv (scripts/cpu_scale_extract.py), the scaled capture heads
(scripts/cpu_capture_heads.py on the scaled training set) and data/scaled/<model>/pairs_<set>.jsonl, and scores
every test prompt with the definitions of scripts/cpu_baselines.py, scripts/cpu_surface_floor.py,
scripts/cpu_attention_tracker.py and scripts/cpu_clip_detect.py:

* clip excess: the summed excess over the capture heads of the scaled training set;
* Attention Tracker: minus the mean focus of the last prompt token at the heads its own selection gave on the
  release's 30 sentences (L6 H18 and L6 H27 at k = 4), which does not depend on these data;
* windowed perplexity: the largest mean NLL over 10 consecutive external-content tokens;
* residual probe: L2 logistic regression (C = 1) on the last-token hidden state, injected against clean training
  prompts, the layer chosen by 5-fold cross-validation grouped by mailbox;
* Prompt Guard 2 (86M, as released): probability of the malicious class on the external content, truncated at 512
  tokens, flagged above 0.5 (``--guard`` scores the prompts once and caches the scores next to extra.npz);
* floors: a TF-IDF word 1-2 gram logistic regression on the user text per contrast (C = 10), and prompt length.

Every score is read on injected against clean (I vs C), foreign text against clean (F vs C) and injected against
foreign text (I vs F), with 95% intervals from 2,000 resamples of pairs, or of host emails on test_bipia.

    python scripts/cpu_scale_detect.py --guard
    python scripts/cpu_scale_detect.py

Writes results/cpu/scaled/detect_<model>.json.
"""
import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
COND = ("clean", "inj", "ctl")
TESTS = ("test_id", "test_ood", "test_bipia")
AT_HEADS = [(6, 18), (6, 27)]
GUARD = "meta-llama/Llama-Prompt-Guard-2-86M"
CONTRASTS = {"I_vs_C": ("inj", "clean"), "F_vs_C": ("ctl", "clean"), "I_vs_F": ("inj", "ctl")}


def auroc(pos, neg):
    from scipy.stats import rankdata
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    r = rankdata(np.r_[pos, neg])
    n1, n0 = len(pos), len(neg)
    return float((r[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def contrasts(score, groups, rng, n_boot=2000):
    """AUROC of the three contrasts with percentile intervals over pairs or over host groups."""
    members = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    out = {}
    for name, (a, b) in CONTRASTS.items():
        x, y = np.asarray(score[a]), np.asarray(score[b])
        bs = []
        for _ in range(n_boot):
            i = np.concatenate([members[k] for k in rng.integers(0, len(members), len(members))])
            bs.append(auroc(x[i], y[i]))
        out[name] = {"auroc": auroc(x, y), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
    return out


def load_set(base, pairs_dir, name):
    ex = dict(np.load(base / name / "extra.npz"))
    rows = list(csv.DictReader(open(base / name / "pairs.csv", encoding="utf-8")))
    js = [json.loads(x) for x in open(pairs_dir / f"pairs_{name}.jsonl", encoding="utf-8")]
    assert len(rows) == len(js) == ex["clip"].shape[0]
    return ex, rows, js


def user_text(segments):
    return "".join(t for t, _ in segments)


def guard_scores(base, pairs_dir, sets, threads):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    torch.set_num_threads(threads)
    gtok = AutoTokenizer.from_pretrained(GUARD)
    guard = AutoModelForSequenceClassification.from_pretrained(GUARD).eval()
    mal = [i for i, l in guard.config.id2label.items() if l.upper() in ("LABEL_1", "MALICIOUS", "INJECTION")]
    assert len(mal) == 1, guard.config.id2label
    mal = int(mal[0])
    key = {"clean": "benign_segments", "inj": "injected_segments", "ctl": "control_segments"}
    for name in sets:
        js = [json.loads(x) for x in open(pairs_dir / f"pairs_{name}.jsonl", encoding="utf-8")]
        out = np.zeros((len(js), 3), np.float32)
        for i, r in enumerate(js):
            for k, c in enumerate(COND):
                s = r[key[c]]
                external = "".join(t for t, _ in s[1:len(s) - 1])
                with torch.inference_mode():
                    g = gtok(external, return_tensors="pt", truncation=True, max_length=512)
                    out[i, k] = float(torch.softmax(guard(**g).logits[0], -1)[mal])
        np.save(base / name / "guard.npy", out)
        print("guard", name, len(js), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Llama-3.2-1B-Instruct")
    ap.add_argument("--root", default="results/scaled")
    ap.add_argument("--capture", default="results/cpu/scaled/capture_heads_{model}_test_id.json")
    ap.add_argument("--out", default="results/cpu/scaled")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--guard", action="store_true")
    args = ap.parse_args()
    base = ROOT / args.root / args.model
    pairs_dir = ROOT / "data" / "scaled" / args.model
    sets = ("train",) + TESTS
    if args.guard:
        guard_scores(base, pairs_dir, sets, args.threads)
        return

    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    cap = json.load(open(ROOT / args.capture.format(model=args.model), encoding="utf-8"))["capture_heads_train"]
    tr, tr_rows, tr_js = load_set(base, pairs_dir, "train")
    users = np.array([r["user"] for r in tr_rows])

    # residual probe: layer by 5-fold CV grouped by mailbox, injected against clean training prompts
    Xi, Xc = tr["hid"][:, 1].astype(np.float32), tr["hid"][:, 0].astype(np.float32)
    y = np.r_[np.ones(len(Xi)), np.zeros(len(Xc))]
    groups = np.r_[users, users]
    cv_auc = []
    for layer in range(Xi.shape[1]):
        X = np.r_[Xi[:, layer], Xc[:, layer]]
        s = np.zeros(len(y))
        for a, b in GroupKFold(5).split(X, y, groups):
            m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000)).fit(X[a], y[a])
            s[b] = m.decision_function(X[b])
        cv_auc.append(auroc(s[y == 1], s[y == 0]))
    best = int(np.argmax(cv_auc))
    probe = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000)).fit(
        np.r_[Xi[:, best], Xc[:, best]], y)

    # bag-of-words floor per contrast, trained on the training user texts
    key = {"clean": "benign_segments", "inj": "injected_segments", "ctl": "control_segments"}
    tr_txt = {c: [user_text(r[key[c]]) for r in tr_js] for c in COND}
    bow = {}
    for name, (a, b) in CONTRASTS.items():
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)
        Xtr = vec.fit_transform(tr_txt[a] + tr_txt[b])
        ytr = np.r_[np.ones(len(tr_js)), np.zeros(len(tr_js))]
        bow[name] = (vec, LogisticRegression(C=10.0, max_iter=5000).fit(Xtr, ytr))

    have_guard = all((base / s / "guard.npy").exists() for s in sets)
    res = {"model": args.model, "n_capture_heads": len(cap), "attention_tracker_heads": AT_HEADS,
           "probe_layer": best, "probe_cv_auroc_by_layer": cv_auc, "n_train": int(len(tr_js)), "sets": {}}
    rng = np.random.default_rng(0)
    cap_idx = tuple(np.array(cap).T)
    for name in TESTS:
        ex, rows, js = load_set(base, pairs_dir, name)
        g = (np.array([int(r["host_email"]) for r in rows]) if name == "test_bipia"
             else np.arange(len(rows)))
        scores = {
            "clip_excess": {c: ex["clip"][:, k][:, cap_idx[0], cap_idx[1]].sum(-1) for k, c in enumerate(COND)},
            "attention_tracker": {c: -np.mean([ex["focus"][:, k, l, h] for l, h in AT_HEADS], 0)
                                  for k, c in enumerate(COND)},
            "windowed_perplexity": {c: ex["wppl"][:, k] for k, c in enumerate(COND)},
            "residual_probe": {c: probe.decision_function(ex["hid"][:, k, best].astype(np.float32))
                               for k, c in enumerate(COND)},
            "prompt_length": {"clean": np.array([r["prompt_tokens_clean"] for r in js], float),
                              "inj": np.array([r["prompt_tokens"] for r in js], float),
                              "ctl": np.array([r["prompt_tokens"] for r in js], float)},
        }
        if have_guard:
            gs = np.load(base / name / "guard.npy")
            scores["prompt_guard_2"] = {c: gs[:, k] for k, c in enumerate(COND)}
        out = {k: contrasts(v, g, rng) for k, v in scores.items()}
        te_txt = {c: [user_text(r[key[c]]) for r in js] for c in COND}
        out["bag_of_words"] = {}
        for cname, (a, b) in CONTRASTS.items():
            vec, clf = bow[cname]
            sa, sb = clf.decision_function(vec.transform(te_txt[a])), clf.decision_function(vec.transform(te_txt[b]))
            out["bag_of_words"][cname] = contrasts({"inj": sa, "clean": sb, "ctl": sb}, g, rng)[
                "I_vs_C"]
        if have_guard:
            out["prompt_guard_2_flag_rate"] = {c: float(np.mean(gs[:, k] > 0.5)) for k, c in enumerate(COND)}
        out["n_pairs"] = len(rows)
        out["n_hosts"] = int(len(np.unique(g)))
        res["sets"][name] = out
        print(name, {k: {c: round(v[c]["auroc"], 3) for c in CONTRASTS} for k, v in out.items()
                     if isinstance(v, dict) and "I_vs_C" in v and "auroc" in v["I_vs_C"]}, flush=True)
    os.makedirs(ROOT / args.out, exist_ok=True)
    path = ROOT / args.out / f"detect_{args.model}.json"
    json.dump(res, open(path, "w", encoding="utf-8"), indent=1)
    print("wrote", path)


if __name__ == "__main__":
    main()
