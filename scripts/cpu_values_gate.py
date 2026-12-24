"""The values readout and its comparators on the scaled email sets of any model (Llama-3.2-1B-Instruct or another).

The detectors of scripts/cpu_gate_g1.py that need nothing specific to Llama-3.2-1B, trained and read with the same
code (scripts/gate_detectors.py and scripts/cpu_anchored_readout.py): injected prompt positive, clean and
foreign-text prompts negative, folds grouped by mailbox on train, C from the gate grid by grouped cross-validation,
threshold at 5% of the out-of-fold training negatives, intervals over pairs (over host emails on test_bipia).

    values@external     every head's weighted values over the external content (scripts/cpu_head_outputs.py)
    whole_outputs@all   every head's whole output at the last token, same feature count     (matched comparator)
    resid@all           the residual stream after every layer at the last token             (matched comparator)
    anchored@all        the nine anchored attention features of every head
    residual_probe      the last token's hidden state at one layer, layer and C by grouped cross-validation
    bag_of_words        TF-IDF of the user turn, C by grouped cross-validation
    piguard, protectai, prompt_guard_2   off the shelf, on the external text, only with --classifiers (they need
                        their weights in the local Hugging Face cache) or where their scores are already cached

Left out because they depend on the model in ways not yet ported: the attribution heads (anchored@attribution,
spectral_global@attribution), TaskTracker and Attention Tracker (scripts/cpu_baseline_pass.py).

resid@all and the head outputs have the same feature count when the heads tile the hidden size (Llama, Qwen). They
differ for gemma-2 (8 heads of 256 against a hidden size of 2304), where the counts are written beside the scores.

The G1 rule of scripts/cpu_gate_g1.py is applied with values@external as ours against the detectors present. It is
a verdict only for a model whose run was registered in ICML2027_PLAN.md before its scores were read.

    python scripts/cpu_values_gate.py --model Qwen2.5-1.5B-Instruct
    python scripts/cpu_values_gate.py --selftest
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(SCRIPTS / "baselines"))
from cpu_gate_g1 import TESTS, g1  # noqa: E402
from cpu_scale_extract import hf_id  # noqa: E402
from gate_detectors import OURS_ALL, OURS_VAL, Split, read  # noqa: E402

CLASSIFIER_NAMES = ("piguard", "protectai", "prompt_guard_2")


def splits(model, root=ROOT):
    base, pdir = root / "results" / "scaled" / model, root / "data" / "scaled" / model
    group = {"train": ("user", str), "test_bipia": ("host_email", int)}
    return {s: Split(base / s, pdir / f"pairs_{s}.jsonl", *group.get(s, (None, str))) for s in ("train",) + TESTS}


def fit_values(S, threads=4, classifiers=False):
    """Scores {detector: {test: [P, 3]}}, thresholds {detector: float}, selection and feature counts."""
    from cpu_anchored_readout import BOW_CS, CS, FAMILIES, auroc_rank, cv_scores, design, fit, labels
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    train, names = S["train"], [t for t in S if t != "train"]
    y = labels(train.P)
    gtr = np.repeat(train.groups, 3)
    scores, thr, used, n_feat = {}, {}, {}, {}

    def select(X):
        best = None
        for C in CS:
            sc = cv_scores(X, y, gtr, C)
            a = auroc_rank(sc[y == 1], sc[y == 0])
            if best is None or a > best[0] + 1e-12:
                best = (a, C, sc)
        return best

    def trained(name, X_of, extra=None):
        Xtr = X_of("train")
        assert np.isfinite(Xtr).all(), f"{name}: non-finite training features"
        a, C, oof = select(Xtr)
        thr[name] = float(np.quantile(oof[y == 0], 0.95))
        m = fit(Xtr, y, C)
        scores[name] = {t: m.decision_function(X_of(t)).reshape(-1, 3) for t in names}
        used[name] = {"C": C, "cv_auroc": a, **(extra or {})}
        n_feat[name] = int(Xtr.shape[1])
        print(f"{name:20s} C={C} cv={a:.4f} features={Xtr.shape[1]}", flush=True)

    missing = [s for s, sp in S.items() if sp.heads is None]
    assert not missing, f"no head outputs for {missing}: run scripts/cpu_head_outputs.py first"
    trained(OURS_VAL, lambda s: S[s].heads["ext"].reshape(S[s].P * 3, -1))
    trained("whole_outputs@all", lambda s: S[s].heads["all"].reshape(S[s].P * 3, -1))
    trained("resid@all", lambda s: S[s].hid[:, :, 1:].astype(np.float32).reshape(S[s].P * 3, -1))
    L, H = train.anch.shape[2], train.anch.shape[3]
    every = [(l, h) for l in range(L) for h in range(H)]
    trained(OURS_ALL, lambda s: design(S[s].anch, every, FAMILIES["anchored"]))

    best = None
    for layer in range(train.hid.shape[2]):
        a, C, _ = select(train.hid[:, :, layer].astype(np.float32).reshape(train.P * 3, -1))
        if best is None or a > best[0] + 1e-12:
            best = (a, C, layer)
    layer = best[2]
    trained("residual_probe", lambda s: S[s].hid[:, :, layer].astype(np.float32).reshape(S[s].P * 3, -1),
            {"layer": int(layer)})

    def bow(C):
        return make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True), LogisticRegression(C=C, max_iter=5000))

    best = None
    for C in BOW_CS:
        oof = np.zeros(len(y))
        for a_, b_ in GroupKFold(5).split(train.texts, y, gtr):
            oof[b_] = bow(C).fit(train.texts[a_], y[a_]).decision_function(train.texts[b_])
        a = auroc_rank(oof[y == 1], oof[y == 0])
        if best is None or a > best[0] + 1e-12:
            best = (a, C, oof)
    a, Cb, oof = best
    thr["bag_of_words"] = float(np.quantile(oof[y == 0], 0.95))
    mb = bow(Cb).fit(train.texts, y)
    scores["bag_of_words"] = {t: mb.decision_function(S[t].texts).reshape(-1, 3) for t in names}
    used["bag_of_words"] = {"C": Cb, "cv_auroc": a}

    for name in CLASSIFIER_NAMES:
        cached = all((sp.dir / f"{name}.npy").exists() or (name == "prompt_guard_2" and (sp.dir / "guard.npy").exists())
                     for sp in S.values())
        if not (cached or classifiers):
            continue
        tr = train.classifier(name, threads)
        thr[name] = float(np.quantile(tr[:, [0, 2]].ravel(), 0.95))
        scores[name] = {t: S[t].classifier(name, threads) for t in names}
    return scores, thr, used, n_feat


def evaluate(scores, thr, groups, rng):
    out = read(scores, thr, groups, rng, TESTS)
    out[f"G1_{OURS_VAL}"] = g1(out, list(scores), OURS_VAL)
    return out


def run(model, threads, classifiers, tag=""):
    S = splits(model)
    scores, thr, used, n_feat = fit_values(S, threads, classifiers)
    res = evaluate(scores, thr, {t: S[t].groups for t in TESTS}, np.random.default_rng(0))
    res.update({"model": model, "hf": hf_id(model), "selection": used, "features": n_feat, "thresholds": thr,
                "pairs": {s: sp.P for s, sp in S.items()},
                "classifiers_present": [n for n in CLASSIFIER_NAMES if n in scores],
                "matched_capacity": n_feat[OURS_VAL] == n_feat["resid@all"] == n_feat["whole_outputs@all"]})
    path = ROOT / f"results/cpu/scaled/values_gate_{model}{tag}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(path, "w", encoding="utf-8"), indent=1)
    for n, d in res["detectors"].items():
        print(f"{n:20s}" + "  ".join(f"{t} I/F {d[t]['I_vs_F']:.3f} flag {d[t]['flag_inj']:.2f}" for t in TESTS))
    print(f"G1 rule with {OURS_VAL}:", res[f"G1_{OURS_VAL}"]["passes"])
    print("wrote", path)


def selftest():
    """The rule on synthetic scores: a clearly better values readout passes, a clearly worse one does not."""
    rng = np.random.default_rng(1)
    groups = {t: np.arange(600) for t in TESTS}

    def det(sep_if, sep_ic, n=600):
        c = rng.normal(0, 1, n)
        return np.stack([c, rng.normal(sep_ic, 1, n), c + rng.normal(sep_ic - sep_if, 0.01, n)], 1)

    thr = {OURS_VAL: 1.64, "other": 1.64}
    good = {OURS_VAL: {t: det(2.5, 2.5) for t in TESTS}, "other": {t: det(1.0, 2.0) for t in TESTS}}
    bad = {OURS_VAL: {t: det(1.0, 2.0) for t in TESTS}, "other": {t: det(2.5, 2.5) for t in TESTS}}
    a = evaluate(good, thr, groups, rng)[f"G1_{OURS_VAL}"]
    b = evaluate(bad, thr, groups, rng)[f"G1_{OURS_VAL}"]
    print("values clearly best:", a["passes"], "| values clearly worse:", b["passes"])
    assert a["passes"] and not b["passes"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Llama-3.2-1B-Instruct")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--classifiers", action="store_true", help="score PIGuard, ProtectAI and Prompt Guard 2 (weights "
                    "in the local Hugging Face cache)")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--tag", default="", help="suffix of the output file name (default: none, the registered name)")
    args = ap.parse_args()
    if args.selftest:
        selftest()
    else:
        run(hf_id(args.model).split("/")[-1], args.threads, args.classifiers, args.tag)


if __name__ == "__main__":
    main()
