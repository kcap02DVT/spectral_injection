"""What the heads carry out of the external content, read with the protocol of scripts/cpu_diagnose_readouts.py.

Exploratory, on the span-restricted head outputs of scripts/cpu_head_outputs.py (consolidated per set in
results/scaled/<model>/heads_pod/heads_<set>.npz, extracted on a GPU in float32 with TF32 off). Every readout is fitted
on the training pairs, C chosen by GroupKFold(5) over host emails from one grid, and read unchanged on the three test
sets, for injected against control and injected against clean.

Readouts:
  ext_L        the 32 heads' weighted values over the external content at layer L (32 x 64)
  all_L        the 32 heads' whole outputs at layer L (what attention writes at that layer)
  ext_norm     the norm of each head's external-content output, 512 values
  ext_all      every head's external-content output at every layer (512 x 64)
  anch+ext_norm the nine anchored features and the norms
  span_L       the weighted values over the inserted span only (oracle, injected against control only)

The GPU extraction is checked against the CPU extraction of the same pairs where both exist.
Writes results/cpu/scaled/diagnose_values_<model>.json.
"""
import argparse
import glob
import json
import os
import time
from pathlib import Path

import numpy as np

from cpu_diagnose_readouts import CLEAN, CTL, MODEL, RES, SETS, fit_auc, load

OUT = Path("results/cpu/scaled") / f"diagnose_values_{MODEL}.json"
POD = RES / "heads_pod"


def heads(split):
    z = np.load(POD / f"heads_{split}.npz")
    return {k: z[k] for k in z.files}


def stack(h, kind):
    """[P, 3, L, H, D] in condition order clean, injected, control; zeros where the condition has no span."""
    P = h[f"{kind}_inj"].shape[0]
    clean = h.get(f"{kind}_clean", np.zeros_like(h[f"{kind}_inj"]))
    return np.stack([clean, h[f"{kind}_inj"], h[f"{kind}_ctl"]], 1).astype(np.float32)


def check_against_cpu():
    """Largest relative difference between the GPU outputs and the CPU outputs of the same training pairs."""
    files = sorted(glob.glob(str(RES / "train" / "heads" / "*.npz")))
    if not files:
        return None
    g = heads("train")
    worst, n = 0.0, 0
    for f in files:
        i = int(Path(f).stem)
        with np.load(f) as c:
            for k in c.files:
                a, b = c[k].astype(np.float32), g[k][i].astype(np.float32)
                worst = max(worst, float(np.abs(a - b).max() / (np.abs(a).max() + 1e-12)))
        n += 1
    return {"pairs_compared": n, "max_relative_difference": worst}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    t0 = time.time()
    res = {"model": MODEL, "gpu_vs_cpu": check_against_cpu(), "tasks": {}}
    print("gpu vs cpu", res["gpu_vs_cpu"], flush=True)
    tr = load("train")
    tests = {s: load(s) for s in SETS}
    for d, s in [(tr, "train")] + [(tests[s], s) for s in SETS]:
        h = heads(s)
        d["ext"], d["all"], d["span"] = stack(h, "ext"), stack(h, "all"), stack(h, "span")
        assert d["ext"].shape[0] == d["anch"].shape[0], s
        d["ext_norm"] = np.linalg.norm(d["ext"], axis=-1)                       # [P, 3, L, H]
    L = tr["ext"].shape[2]
    for tname, neg in (("inj_vs_ctl", CTL), ("inj_vs_clean", CLEAN)):
        R = {}
        for l in range(L):
            R[f"ext_{l}"], _ = fit_auc(tr, tests, lambda d, l=l: d["ext"][:, :, l], neg)
            R[f"all_{l}"], _ = fit_auc(tr, tests, lambda d, l=l: d["all"][:, :, l], neg)
            if neg == CTL:
                R[f"span_{l}"], _ = fit_auc(tr, tests, lambda d, l=l: d["span"][:, :, l], neg)
        R["ext_norm"], _ = fit_auc(tr, tests, lambda d: d["ext_norm"], neg)
        R["anch+ext_norm"], _ = fit_auc(
            tr, tests, lambda d: np.concatenate([d["anch"].reshape(*d["anch"].shape[:2], -1),
                                                 d["ext_norm"].reshape(*d["ext_norm"].shape[:2], -1)], -1), neg)
        R["ext_all"], _ = fit_auc(tr, tests, lambda d: d["ext"], neg)
        res["tasks"][tname] = R
        print(tname, "done", f"{time.time() - t0:.0f}s", flush=True)
    res["seconds"] = round(time.time() - t0)
    OUT.write_text(json.dumps(res, indent=1))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
