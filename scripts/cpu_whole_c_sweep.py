"""Whole head outputs at every C of the gate's grid, Llama-3.2-1B-Instruct (audit of the matched comparator).

The gate's training cross-validation ties the three C values of whole_outputs@all within 3e-4, so the selected C
depends on float rounding of the stored head outputs. This reads the comparator at each C, with TELL's AUROCs from the
gate beside it, so the paper can report the range. Same protocol as scripts/cpu_values_gate.py (standardised L2
logistic regression, five folds grouped by mailbox, injected against clean and foreign text).

    python scripts/cpu_whole_c_sweep.py
-> results/cpu/scaled/whole_outputs_c_sweep_Llama-3.2-1B-Instruct.json
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "baselines"))
MODEL = "Llama-3.2-1B-Instruct"
TESTS = ("test_id", "test_ood", "test_bipia")


def load(s, P):
    z = np.load(ROOT / f"results/scaled/{MODEL}/heads_pod/heads_{s}.npz")
    return np.stack([z[f"all_{c}"] for c in ("clean", "inj", "ctl")], 1).reshape(P * 3, -1).astype(np.float32)


def main():
    from cpu_anchored_readout import CS, auroc_rank, cv_scores, fit, labels
    from cpu_values_gate import splits
    S = splits(MODEL)
    y, g = labels(S["train"].P), np.repeat(S["train"].groups, 3)
    X = load("train", S["train"].P)
    gate = json.load(open(ROOT / f"results/cpu/scaled/gate_g1_{MODEL}.json"))["detectors"]
    res = {"model": MODEL, "by_C": {}, "gate_whole": {t: gate["whole_outputs@all"][t]["I_vs_F"] for t in TESTS},
           "gate_tell": {t: gate["values@external"][t]["I_vs_F"] for t in TESTS}}
    for C in CS:
        sc = cv_scores(X, y, g, C)
        m = fit(X, y, C)
        r = {"cv_auroc": auroc_rank(sc[y == 1], sc[y == 0])}
        for t in TESTS:
            s = m.decision_function(load(t, S[t].P)).reshape(-1, 3)
            r[t] = auroc_rank(s[:, 1], s[:, 2])
        res["by_C"][str(C)] = r
        print(C, r, flush=True)
    res["tell_above_whole_at_every_C"] = bool(all(res["gate_tell"][t] > r[t] for r in res["by_C"].values() for t in TESTS))
    json.dump(res, open(ROOT / f"results/cpu/scaled/whole_outputs_c_sweep_{MODEL}.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "by_C"}))


if __name__ == "__main__":
    main()
