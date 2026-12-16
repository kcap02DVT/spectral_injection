"""Paired intervals for the external-content readout against every readout it was compared with (exploratory).

Each readout is refitted on the training pairs at the C its diagnosis selected by grouped cross-validation
(results/cpu/scaled/diagnose_readouts_*.json, diagnose_values_*.json, capacity_control_*.json) and read on the
three test sets. The difference of test AUROC between the external-content readout and each other readout is
resampled over host emails (2000 group-bootstrap draws, the two readouts on the same draw), for injected against
control and injected against clean.

Writes results/cpu/scaled/paired_intervals_<model>.json.
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from cpu_diagnose_readouts import CLEAN, CTL, MODEL, SETS, load, task
from cpu_diagnose_values import heads, stack

DIR = Path("results/cpu/scaled")
OUT = DIR / f"paired_intervals_{MODEL}.json"
N_BOOT = 2000


def chosen_c():
    """{task: {readout: C}} from the three diagnosis files."""
    dr = json.load(open(DIR / f"diagnose_readouts_{MODEL}.json"))["tasks"]
    cc = json.load(open(DIR / f"capacity_control_{MODEL}.json"))["tasks"]
    out = {}
    for t in ("inj_vs_ctl", "inj_vs_clean"):
        best = dr[t]["resid_best_layer_by_train_cv"]
        out[t] = {"ext_all": cc[t]["ext_all"]["C"], "all_all": cc[t]["all_all"]["C"], "rest_all": cc[t]["rest_all"]["C"],
                  "resid_all": cc[t]["resid_all"]["C"], "attn_all": dr[t]["attn_all"]["C"],
                  f"resid_{best}": dr[t][f"resid_{best}"]["C"], "resid_7": dr[t]["resid_7"]["C"]}
    return out


def features(d, name):
    if name == "attn_all":
        return d["anch"]
    if name.startswith("resid_") and name != "resid_all":
        return d["hid"][:, :, int(name.split("_")[1])]
    return {"ext_all": d["ext"], "all_all": d["all"], "rest_all": d["all"] - d["ext"],
            "resid_all": d["hid"][:, :, 1:]}[name]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=3)
    args = ap.parse_args()
    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    t0 = time.time()
    tr = load("train")
    tests = {s: load(s) for s in SETS}
    for d, s in [(tr, "train")] + [(tests[s], s) for s in SETS]:
        h = heads(s)
        d["ext"], d["all"] = stack(h, "ext"), stack(h, "all")
        d["hid"] = d["hid"].astype(np.float32)
    Cs = chosen_c()
    rng = np.random.default_rng(0)
    res = {"model": MODEL, "n_boot": N_BOOT, "C": Cs, "tasks": {}}
    for tname, neg in (("inj_vs_ctl", CTL), ("inj_vs_clean", CLEAN)):
        scores = {}
        for name, C in Cs[tname].items():
            X, y, _ = task(tr, features(tr, name), neg)
            m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000)).fit(X, y)
            scores[name] = {s: m.decision_function(task(d, features(d, name), neg)[0]) for s, d in tests.items()}
            print(tname, name, f"{time.time() - t0:.0f}s", flush=True)
        R = {}
        for s, d in tests.items():
            _, y, g = task(d, features(d, "attn_all"), neg)
            groups = np.unique(g)
            members = [np.flatnonzero(g == k) for k in groups]
            draws = [np.concatenate([members[j] for j in rng.integers(0, len(members), len(members))])
                     for _ in range(N_BOOT)]
            base = scores["ext_all"][s]
            R[s] = {"n_groups": int(len(groups)), "auroc": {n: round(roc_auc_score(y, sc[s]), 4) for n, sc in scores.items()},
                    "ext_all_minus": {}}
            for n, sc in scores.items():
                if n == "ext_all":
                    continue
                diff = [roc_auc_score(y[b], base[b]) - roc_auc_score(y[b], sc[s][b]) for b in draws]
                R[s]["ext_all_minus"][n] = {"diff": round(roc_auc_score(y, base) - roc_auc_score(y, sc[s]), 4),
                                            "ci95": [round(float(np.percentile(diff, 2.5)), 4),
                                                     round(float(np.percentile(diff, 97.5)), 4)],
                                            "share_draws_above_zero": round(float(np.mean(np.array(diff) > 0)), 4)}
        res["tasks"][tname] = R
    res["seconds"] = round(time.time() - t0)
    OUT.write_text(json.dumps(res, indent=1))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
