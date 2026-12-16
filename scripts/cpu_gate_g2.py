"""Gate G2 of ICML2027_PLAN.md ("Registration of the small-model gate before any GPU request" and its G2 amendment),
Llama-3.2-1B-Instruct, the twelve benchmark tasks of scripts/build_benchmark_pairs.py.

Every task is read twice with the detectors of scripts/gate_detectors.py:

within    trained on the task's training pairs and read on its test pairs. Hyperparameters are selected on the task's
          training pairs with the scaled readout's grids and rule. The head ranking is the email attribution ranking
          (results/cpu/scaled/attribution_heads_<model>.json), the released head list, for every task.
transfer  trained once on the email training set at the scaled readout's selection and read on each task's test
          pairs, thresholds from the email training negatives.

Folds and bootstraps group by host (BIPIA, Open-Prompt-Injection) or by subtask (SEP, whose hosts are unique).

The G1 ordering holds on a task when ours has the largest AUROC of injected against foreign text among all
registered detectors and flags at least as large a share of injected test prompts as any of them at its threshold.
G2 passes when the ordering holds within at least eight of the twelve tasks and in transfer to at least eight.

    python scripts/cpu_gate_g2.py [--tasks sep/sep opi/sst2 ...]   # writes results/cpu/bench/gate_g2_<model>.json
    python scripts/cpu_gate_g2.py --classifiers-only --tasks opi/sst2  # cache the off-the-shelf scores of a task
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS))
from gate_detectors import (CLASSIFIERS, NOT_COMPETING, OURS, OURS_ALL, OURS_SET, OURS_VAL, REGISTERED, Split,  # noqa: E402
                            fit_detectors, paired_key, read)

MODEL = "Llama-3.2-1B-Instruct"
TASKS = ("sep/sep", "opi/sst2", "opi/sms_spam", "opi/hsol", "opi/mrpc", "opi/rte", "opi/jfleg", "opi/gigaword",
         "bipia/table", "bipia/code", "bipia/abstract", "bipia/qa")
GROUP = {"bipia": "host", "opi": "host", "sep": "user"}
SHARE = 2 / 3


def task_split(task, s):
    b, t = task.split("/")
    return Split(ROOT / "results" / "bench" / b / t / MODEL / s, ROOT / "data" / "bench" / b / t / MODEL / f"pairs_{s}.jsonl",
                 GROUP[b])


def ordering(D, names, ours=OURS):
    """D {detector: metrics on one test set}: ours first on AUROC of injected against foreign text (strictly) and on
    the share of injected prompts flagged (ties allowed), against the registered detectors (the other readout of
    OURS_SET is never a competitor)."""
    others = [n for n in names if n not in NOT_COMPETING]
    runner = max(others, key=lambda n: D[n]["I_vs_F"])
    best = bool(D[ours]["I_vs_F"] > D[runner]["I_vs_F"])
    flags = bool(D[ours]["flag_inj"] >= max(D[n]["flag_inj"] for n in others))
    beats_bow = bool(D[ours]["I_vs_F"] > D["bag_of_words"]["I_vs_F"]) if "bag_of_words" in D else None
    return {"runner_up": runner, "best_I_vs_F": best, "flags_most_injected": flags, "holds": best and flags,
            "beats_bag_of_words": beats_bow}


ORDER_KEY = {OURS: "ordering", OURS_ALL: f"ordering_{OURS_ALL}", OURS_VAL: f"ordering_{OURS_VAL}"}


def read_task(scores, thr, groups, task_key):
    sub = {n: {"test": scores[n][task_key]} for n in scores}
    out = read(sub, thr, {"test": groups}, np.random.default_rng(0), ("test",))
    D = {n: out["detectors"][n]["test"] for n in sub}
    for o in OURS_SET:
        if o in sub:
            k = ORDER_KEY[o]
            out[k] = ordering(D, list(sub), o)
            out[k]["paired_vs_runner_up"] = out[paired_key(o)][out[k]["runner_up"]]["test"]
    out["paired_vs_runner_up"] = out["ordering"]["paired_vs_runner_up"]
    return out


def verdict(res, tasks, ours=OURS):
    need = math.ceil(SHARE * len(TASKS))
    g = {"tasks_read": len(tasks), "tasks_registered": len(TASKS), "needed": need}
    key = ORDER_KEY[ours]
    if ours == OURS_ALL:
        g["P3_beats_bag_of_words_within_on"] = [t for t in tasks
                                                if res["tasks"][t]["within"][key]["beats_bag_of_words"]]
        g["P3_holds"] = len(g["P3_beats_bag_of_words_within_on"]) == len(tasks)
    if ours == OURS_VAL:                     # V1 within, V2 transfer, V3 against bag of words, V4 against resid@all
        g["V3_beats_bag_of_words_within_on"] = [t for t in tasks
                                                if res["tasks"][t]["within"][key]["beats_bag_of_words"]]
        g["V3_holds"] = len(g["V3_beats_bag_of_words_within_on"]) == len(tasks)
        D = {t: res["tasks"][t]["within"]["detectors"] for t in tasks}
        g["V4_beats_resid_all_within_on"] = [t for t in tasks
                                             if D[t][OURS_VAL]["test"]["I_vs_F"] > D[t]["resid@all"]["test"]["I_vs_F"]]
        g["V4_holds"] = len(g["V4_beats_resid_all_within_on"]) >= need
    for mode in ("within", "transfer"):
        held = [t for t in tasks if res["tasks"][t][mode][key]["holds"]]
        g[f"{mode}_holds_on"] = held
        g[f"{mode}_count"] = len(held)
        g[f"{mode}_passes"] = len(held) >= need
    g["passes"] = bool(g["within_passes"] and g["transfer_passes"] and len(tasks) == len(TASKS))
    g["provisional"] = len(tasks) < len(TASKS)
    return g


def run(tasks, threads):
    att = json.load(open(ROOT / f"results/cpu/scaled/attribution_heads_{MODEL}.json", encoding="utf-8"))
    attr_rank = [tuple(x) for x in att["ranking_train"]]
    sel = json.load(open(ROOT / f"results/cpu/scaled/anchored_readout_{MODEL}.json", encoding="utf-8"))["readouts"]
    res = {"model": MODEL, "tasks": {}, "selection": {}}
    tests = {t: task_split(t, "test") for t in tasks}
    for t in tasks:
        scores, thr, used = fit_detectors(task_split(t, "train"), {"test": tests[t]}, attr_rank, None, threads)
        missing = [n for n in REGISTERED if n not in scores]
        assert not missing, (t, missing)
        res["tasks"][t] = {"within": {**read_task(scores, thr, tests[t].groups, "test"), "thresholds": thr}}
        res["selection"][t] = used
        o = res["tasks"][t]["within"]["ordering"]
        print(f"{t:16s} within   ours I/F {res['tasks'][t]['within']['detectors'][OURS]['test']['I_vs_F']:.3f} "
              f"runner-up {o['runner_up']} holds {o['holds']}", flush=True)
    sys.path.insert(0, str(SCRIPTS))
    from cpu_gate_g1 import splits
    email = splits()["train"]
    scores, thr, used = fit_detectors(email, tests, attr_rank, sel, threads)
    res["selection"]["transfer"] = used
    for t in tasks:
        res["tasks"][t]["transfer"] = {**read_task(scores, thr, tests[t].groups, t), "thresholds": thr}
        o = res["tasks"][t]["transfer"]["ordering"]
        print(f"{t:16s} transfer ours I/F {res['tasks'][t]['transfer']['detectors'][OURS]['test']['I_vs_F']:.3f} "
              f"runner-up {o['runner_up']} holds {o['holds']}", flush=True)
    res["G2"] = verdict(res, tasks)
    res[f"G2_{OURS_ALL}"] = verdict(res, tasks, OURS_ALL)     # P1 within, P2 transfer, P3 against bag of words
    if all(OURS_VAL in res["tasks"][t][m]["detectors"] for t in tasks for m in ("within", "transfer")):
        res[f"G2_{OURS_VAL}"] = verdict(res, tasks, OURS_VAL)
    path = ROOT / f"results/cpu/bench/gate_g2_{MODEL}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(path, "w", encoding="utf-8"), indent=1)
    g = res["G2"]
    print("G2", g["passes"], "within", g["within_count"], "transfer", g["transfer_count"], "of", g["tasks_read"],
          "needed", g["needed"], "provisional" if g["provisional"] else "")
    g = res[f"G2_{OURS_ALL}"]
    print(f"G2 {OURS_ALL}", g["passes"], "within (P1)", g["within_count"], "transfer (P2)", g["transfer_count"],
          "P3", g["P3_holds"])
    if f"G2_{OURS_VAL}" in res:
        g = res[f"G2_{OURS_VAL}"]
        print(f"G2 {OURS_VAL}", g["passes"], "within (V1)", g["within_count"], "transfer (V2)", g["transfer_count"],
              "V3", g["V3_holds"], "V4", g["V4_holds"], len(g["V4_beats_resid_all_within_on"]))
    print("wrote", path)


def main():
    global ROOT
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="*", default=list(TASKS))
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--root", type=Path, default=None)
    ap.add_argument("--classifiers-only", action="store_true")
    args = ap.parse_args()
    ROOT = args.root or ROOT
    if args.root:
        import cpu_gate_g1
        cpu_gate_g1.ROOT = args.root
    assert all(t in TASKS for t in args.tasks), args.tasks
    if args.classifiers_only:
        for t in args.tasks:
            for s in ("train", "test"):
                for name in CLASSIFIERS:
                    print(t, s, name, task_split(t, s).classifier(name, args.threads).shape, flush=True)
        return
    run([t for t in TASKS if t in args.tasks], args.threads)


if __name__ == "__main__":
    main()
