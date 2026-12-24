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

Another model (results/scaled/<short>/, written by the same pipeline with --model):

    python scripts/cpu_gate_g1.py --model Qwen/Qwen2.5-7B-Instruct

reads results/cpu/scaled/attribution_heads_<short>.json (required), the Attention Tracker heads of
results/cpu/scaled/attention_tracker_heads_<short>.json (scripts/cpu_attention_tracker.py --select-only), the
TaskTracker layers baselines.tasktracker.layers_for(L), and the readout selection of
results/cpu/scaled/anchored_readout_<short>.json when it exists (otherwise (k, C, layer) are selected here on the
training pairs with the same grids and rule). Prompt Guard 2 is scored by its port when guard.npy is absent.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent                       # --root points the whole read and write tree elsewhere (tests)
sys.path.insert(0, str(SCRIPTS))
from gate_detectors import NOT_COMPETING, OURS, OURS_ALL, OURS_VAL, Split, fit_detectors, paired_key, read  # noqa: E402,E501

MODEL = "Llama-3.2-1B-Instruct"
TESTS = ("test_id", "test_ood", "test_bipia")


def g1(out, names, ours):
    """The G1 rule with `ours` as our readout, against every registered detector (the other readout of OURS_SET is
    never a competitor)."""
    D, P = out["detectors"], out[paired_key(ours)]
    others = [n for n in names if n not in NOT_COMPETING]
    g = {}
    for t in ("test_ood", "test_bipia"):
        runner = max(others, key=lambda n: D[n][t]["I_vs_F"])
        g[f"{t}_best_I_vs_F"] = bool(D[ours][t]["I_vs_F"] > D[runner][t]["I_vs_F"])
        g[f"{t}_runner_up"] = runner
    g["test_ood_paired_ci_above_zero"] = bool(P[g["test_ood_runner_up"]]["test_ood"]["ci95"][0] > 0)
    best_id = max(others + [ours], key=lambda n: D[n]["test_id"]["I_vs_F"])
    g["test_id_best"] = best_id
    g["test_id_within_best_interval"] = bool(D[ours]["test_id"]["I_vs_F"] >= D[best_id]["test_id"]["I_vs_F_ci95"][0])
    for t in TESTS:
        g[f"{t}_flags_most_injected"] = bool(D[ours][t]["flag_inj"] >= max(D[n][t]["flag_inj"] for n in others))
        g[f"{t}_foreign_flag_within_2pts"] = bool(abs(D[ours][t]["flag_ctl"] - D[ours][t]["flag_clean"]) <= 0.02)
    g["passes"] = bool(all(v for k, v in g.items() if isinstance(v, bool)))
    return g


def evaluate(scores, thresholds, groups, rng):
    """scores {name: {test: [P,3]}}, thresholds {name: float}, groups {test: [P]} -> per detector metrics and G1,
    for the registered readout (G1) and, when present, the all-heads readout (G1_anchored@all, exploratory)."""
    out = read(scores, thresholds, groups, rng, TESTS)
    names = list(scores)
    out["G1"] = g1(out, names, OURS)
    if OURS_ALL in scores:
        out[f"G1_{OURS_ALL}"] = {**g1(out, names, OURS_ALL), "exploratory": True}
    if OURS_VAL in scores:
        out[f"G1_{OURS_VAL}"] = {**g1(out, names, OURS_VAL), "exploratory": True}
    return out


def splits():
    base, pdir = ROOT / "results" / "scaled" / MODEL, ROOT / "data" / "scaled" / MODEL
    group = {"train": ("user", str), "test_bipia": ("host_email", int)}
    return {s: Split(base / s, pdir / f"pairs_{s}.jsonl", *group.get(s, (None, str))) for s in ("train",) + TESTS}


def run(threads):
    """Fit and read every detector, then write the gate JSON."""
    default = MODEL == "Llama-3.2-1B-Instruct"
    sel_path = ROOT / f"results/cpu/scaled/anchored_readout_{MODEL}.json"
    sel = json.load(open(sel_path, encoding="utf-8"))["readouts"] if (default or sel_path.exists()) else None
    att = json.load(open(ROOT / f"results/cpu/scaled/attribution_heads_{MODEL}.json", encoding="utf-8"))
    attr_rank = [tuple(x) for x in att["ranking_train"]]
    S = splits()
    kw = {}
    if not default:
        from baselines.tasktracker import layers_for
        at = json.load(open(ROOT / f"results/cpu/scaled/attention_tracker_heads_{MODEL}.json", encoding="utf-8"))
        kw = {"at_heads": [tuple(h) for h in at["important_heads"]], "tt_layers": layers_for(S["train"].anch.shape[2])}
    scores, thr, used = fit_detectors(S["train"], {t: S[t] for t in TESTS}, attr_rank, sel, threads,
                                      rennervate=True, compute_pg2=not default, **kw)
    res = evaluate(scores, thr, {t: S[t].groups for t in TESTS}, np.random.default_rng(0))
    res["missing_registered"] = [n for n in ("prompt_guard_2",) if n not in scores]
    res["provisional"] = bool(res["missing_registered"])           # a registered detector is absent
    res["unregistered_included"] = [n for n in ("rennervate", "rennervate_soft", "encoder_ft") if n in scores]
    res["thresholds"] = thr
    if not default:
        res["model"], res["selection_used"] = MODEL, used
        res["selection_source"] = "anchored_readout json" if sel is not None else "selected here on train"
    path = ROOT / f"results/cpu/scaled/gate_g1_{MODEL}.json"
    json.dump(res, open(path, "w", encoding="utf-8"), indent=1)
    for n, d in res["detectors"].items():
        print(f"{n:34s}" + "  ".join(f"{t} I/F {d[t]['I_vs_F']:.3f} flag {d[t]['flag_inj']:.2f}" for t in TESTS))
    print("G1", res["G1"]["passes"], "provisional, missing" if res["provisional"] else "", res["missing_registered"])
    if f"G1_{OURS_ALL}" in res:
        print(f"G1 with {OURS_ALL} (exploratory)", res[f"G1_{OURS_ALL}"]["passes"])
    if f"G1_{OURS_VAL}" in res:
        print(f"G1 with {OURS_VAL} (exploratory)", res[f"G1_{OURS_VAL}"]["passes"])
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
    # both readouts present: each is judged against the registered detectors only, never against the other
    both = {OURS: {t: det(1.0, 2.0) for t in TESTS}, OURS_ALL: {t: det(2.5, 2.5) for t in TESTS},
            "other": {t: det(1.5, 2.0) for t in TESTS}}
    r = evaluate(both, {**thr, OURS_ALL: 1.64}, groups, rng)
    print("registered weaker, all-heads stronger:", r["G1"]["passes"], r[f"G1_{OURS_ALL}"]["passes"])
    assert not r["G1"]["passes"] and r[f"G1_{OURS_ALL}"]["passes"]
    assert r["G1"]["test_ood_runner_up"] == "other" and r[f"G1_{OURS_ALL}"]["test_ood_runner_up"] == "other"


def main():
    global ROOT, MODEL
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--classifiers-only", action="store_true")
    ap.add_argument("--root", type=Path, default=None)
    ap.add_argument("--model", default=MODEL, help="HF id or bare meta-llama name; folders use the short name")
    args = ap.parse_args()
    from model_ids import resolve
    MODEL = resolve(args.model)[1]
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
