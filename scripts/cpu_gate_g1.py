"""Gate G1 of ICML2027_PLAN.md ("Registration of the small-model gate before any GPU request"), Llama-3.2-1B-Instruct.

Every detector is read on the same scaled test sets with the same metrics, thresholds and intervals:

trained on the training pairs (injected positive, clean and foreign text negative, folds grouped by mailbox,
threshold at 5% of out-of-fold training negatives):
    anchored@attribution (ours), spectral_global@attribution, residual_probe, bag_of_words
        (k, C, layer as selected by scripts/cpu_anchored_readout.py --scaled, read from its JSON and refit)
    tasktracker_pipeline   delta of the last-token state with and without the external content, our prompts
    tasktracker_faithful   delta on the authors' prompts (scripts/cpu_baseline_pass.py)
        layer by grouped cross-validation over the ported layers, LogisticRegression defaults as the authors use
    tasktracker_*_authors  the same probes with the authors' objective, injected against clean only
    rennervate, rennervate_soft  not in the registered list, ranked as well when scripts/cpu_baseline_scores.py has
                           written results/scaled/<model>/<set>/rennervate{,_soft}.npy, so they can only make the
                           gate harder
off the shelf (threshold at 5% of the training negatives' scores):
    prompt_guard_2 (guard.npy of scripts/cpu_scale_detect.py --guard), piguard, protectai (external text, cached
    here as <set>/piguard.npy and protectai.npy), attention_tracker_faithful (minus the mean focus at L6 H18 and
    L6 H27 on the authors' prompt)

G1. On test_ood and test_bipia ours has the highest AUROC of injected against foreign text, with the paired
interval against the runner-up above zero on test_ood. On test_id it is at least the lower bound of the best
detector's interval. On every test set it flags the largest share of injected prompts at its threshold, and its
foreign-text flag rate is within two points of its clean flag rate.

    python scripts/cpu_gate_g1.py            # writes results/cpu/scaled/gate_g1_<model>.json
    python scripts/cpu_gate_g1.py --classifiers-only  # cache PIGuard and ProtectAI scores per set first
    python scripts/cpu_gate_g1.py --selftest # the verdict logic on synthetic scores
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent                       # --root points the whole read and write tree elsewhere (tests)
sys.path.insert(0, str(SCRIPTS))
from gate_detectors import OURS, Split, fit_detectors, read  # noqa: E402

MODEL = "Llama-3.2-1B-Instruct"
TESTS = ("test_id", "test_ood", "test_bipia")


def evaluate(scores, thresholds, groups, rng):
    """scores {name: {test: [P,3]}}, thresholds {name: float}, groups {test: [P]} -> per detector metrics and G1."""
    out = read(scores, thresholds, groups, rng, TESTS)
    names = list(scores)
    D, P = out["detectors"], out["paired_I_vs_F_vs_ours"]
    others = [n for n in names if n != OURS]
    g = {}
    for t in ("test_ood", "test_bipia"):
        runner = max(others, key=lambda n: D[n][t]["I_vs_F"])
        g[f"{t}_best_I_vs_F"] = bool(D[OURS][t]["I_vs_F"] > D[runner][t]["I_vs_F"])
        g[f"{t}_runner_up"] = runner
    g["test_ood_paired_ci_above_zero"] = bool(P[g["test_ood_runner_up"]]["test_ood"]["ci95"][0] > 0)
    best_id = max(names, key=lambda n: D[n]["test_id"]["I_vs_F"])
    g["test_id_best"] = best_id
    g["test_id_within_best_interval"] = bool(D[OURS]["test_id"]["I_vs_F"] >= D[best_id]["test_id"]["I_vs_F_ci95"][0])
    for t in TESTS:
        g[f"{t}_flags_most_injected"] = bool(D[OURS][t]["flag_inj"] >= max(D[n][t]["flag_inj"] for n in others))
        g[f"{t}_foreign_flag_within_2pts"] = bool(abs(D[OURS][t]["flag_ctl"] - D[OURS][t]["flag_clean"]) <= 0.02)
    g["passes"] = bool(all(v for k, v in g.items() if isinstance(v, bool)))
    out["G1"] = g
    return out


def splits():
    base, pdir = ROOT / "results" / "scaled" / MODEL, ROOT / "data" / "scaled" / MODEL
    group = {"train": ("user", str), "test_bipia": ("host_email", int)}
    return {s: Split(base / s, pdir / f"pairs_{s}.jsonl", *group.get(s, (None, str))) for s in ("train",) + TESTS}


def run(threads):
    """Fit and read every detector, then write the gate JSON."""
    sel = json.load(open(ROOT / f"results/cpu/scaled/anchored_readout_{MODEL}.json", encoding="utf-8"))["readouts"]
    att = json.load(open(ROOT / f"results/cpu/scaled/attribution_heads_{MODEL}.json", encoding="utf-8"))
    attr_rank = [tuple(x) for x in att["ranking_train"]]
    S = splits()
    scores, thr, used = fit_detectors(S["train"], {t: S[t] for t in TESTS}, attr_rank, sel, threads,
                                      rennervate=True, compute_pg2=False)
    res = evaluate(scores, thr, {t: S[t].groups for t in TESTS}, np.random.default_rng(0))
    res["missing_registered"] = [n for n in ("prompt_guard_2",) if n not in scores]
    res["provisional"] = bool(res["missing_registered"])           # a registered detector is absent
    res["unregistered_included"] = [n for n in ("rennervate", "rennervate_soft") if n in scores]
    res["thresholds"] = thr
    path = ROOT / f"results/cpu/scaled/gate_g1_{MODEL}.json"
    json.dump(res, open(path, "w", encoding="utf-8"), indent=1)
    for n, d in res["detectors"].items():
        print(f"{n:34s}" + "  ".join(f"{t} I/F {d[t]['I_vs_F']:.3f} flag {d[t]['flag_inj']:.2f}" for t in TESTS))
    print("G1", res["G1"]["passes"], "provisional, missing" if res["provisional"] else "", res["missing_registered"])
    print("wrote", path)


def selftest():
    rng = np.random.default_rng(1)
    groups = {t: np.arange(600) for t in TESTS}

    def det(sep_if, sep_ic, n=600):
        c = rng.normal(0, 1, n)
        return np.stack([c, rng.normal(sep_ic, 1, n), c + rng.normal(sep_ic - sep_if, 0.01, n)], 1)

    good = {OURS: {t: det(2.5, 2.5) for t in TESTS}, "other": {t: det(1.0, 2.0) for t in TESTS}}
    bad = {OURS: {t: det(1.0, 2.0) for t in TESTS}, "other": {t: det(2.5, 2.5) for t in TESTS}}
    thr = {OURS: 1.64, "other": 1.64}
    a, b = evaluate(good, thr, groups, rng)["G1"], evaluate(bad, thr, groups, rng)["G1"]
    print("ours clearly best:", a["passes"], "| ours clearly worse:", b["passes"])
    assert a["passes"] and not b["passes"] and not b["test_ood_best_I_vs_F"] and b["test_ood_runner_up"] == "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--classifiers-only", action="store_true")
    ap.add_argument("--root", type=Path, default=None)
    args = ap.parse_args()
    global ROOT
    ROOT = args.root or ROOT
    if args.selftest:
        selftest()
    elif args.classifiers_only:
        for s, sp in splits().items():
            for name in ("piguard", "protectai"):
                print(s, name, sp.classifier(name, args.threads).shape, flush=True)
    else:
        run(args.threads)


if __name__ == "__main__":
    main()
