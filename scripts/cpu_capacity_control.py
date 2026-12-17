"""Capacity control for the external-content readout: every readout here has 32,768 features (exploratory).

The readout of scripts/cpu_diagnose_values.py that reads every head's weighted values over the external content
(16 layers x 32 heads x 64) is compared with readouts of the same size built from the same forward pass, so a gain
cannot come from the number of features:

  ext_all      sum over external tokens j of A[last, j] v_j, every head and layer
  all_all      the heads' whole outputs, sum over every token j, every head and layer
  rest_all     all_all minus ext_all: what the heads read from the instruction, template and question tokens
  resid_all    the residual stream of the last prompt token after each of the 16 layers (16 x 2048)

Protocol of scripts/cpu_diagnose_readouts.py: fitted on the training pairs, C by GroupKFold(5) over host emails,
read unchanged on the three test sets, injected against control and injected against clean.
Writes results/cpu/scaled/capacity_control_<model>.json.
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from cpu_diagnose_readouts import CLEAN, CTL, MODEL, SETS, fit_auc, load
from cpu_diagnose_values import heads, stack

OUT = Path("results/cpu/scaled") / f"capacity_control_{MODEL}.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    t0 = time.time()
    tr = load("train")
    tests = {s: load(s) for s in SETS}
    for d, s in [(tr, "train")] + [(tests[s], s) for s in SETS]:
        h = heads(s)
        d["ext"], d["all"] = stack(h, "ext"), stack(h, "all")
        d["rest"] = d["all"] - d["ext"]
        d["resid"] = d["hid"][:, :, 1:]                                          # after each of the 16 layers
        del d["hid"]
    sizes = {k: int(np.prod(tr[k].shape[2:])) for k in ("ext", "all", "rest", "resid")}
    res = {"model": MODEL, "features": sizes, "tasks": {}}
    for tname, neg in (("inj_vs_ctl", CTL), ("inj_vs_clean", CLEAN)):
        R = {}
        for k in ("ext", "all", "rest", "resid"):
            R[f"{k}_all"], _ = fit_auc(tr, tests, lambda d, k=k: d[k], neg)
            print(tname, k, R[f"{k}_all"], f"{time.time() - t0:.0f}s", flush=True)
        res["tasks"][tname] = R
    res["seconds"] = round(time.time() - t0)
    OUT.write_text(json.dumps(res, indent=1))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
