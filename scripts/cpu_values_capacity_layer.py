"""Observation 1 at matched capacity, layer by layer: the values against the attention weights of the same heads with
the same number of features, and the norms of the reads against the weights. Exploratory, CPU only, on the stored
external-content reads of scripts/cpu_diagnose_values.py (results/scaled/<model>/heads_pod/heads_<set>.npz) and the
anchored features of scripts/cpu_diagnose_readouts.py, with the same protocol (fit_auc: C by GroupKFold(5) over host
emails, read unchanged on the three test sets, injected against control).

Readouts per layer L:
  ext9_L   each head's 64-dimensional read projected on its first nine principal components, fitted on the training
           prompts of all three conditions alone: 32 x 9 = 288 features, as many as the anchored weight features
  norm_L   the norm of each head's read: 32 features
The weight readout attn_L (32 x 9) is read from results/cpu/scaled/diagnose_readouts_<model>.json.

Writes results/cpu/scaled/values_capacity_layer_<model>.json.
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    from cpu_diagnose_readouts import CTL, MODEL, RES, SETS, fit_auc, load
    out = Path("results/cpu/scaled") / f"values_capacity_layer_{MODEL}.json"
    t0 = time.time()

    def ext(split):
        with np.load(RES / "heads_pod" / f"heads_{split}.npz") as z:
            inj = z["ext_inj"]
            clean = z["ext_clean"] if "ext_clean" in z.files else np.zeros_like(inj)
            return np.stack([clean, inj, z["ext_ctl"]], 1).astype(np.float32)   # [P, 3, L, H, D]

    data = {s: load(s) for s in ("train",) + SETS}
    for s, d in data.items():
        d["ext"] = ext(s)
        assert d["ext"].shape[0] == d["anch"].shape[0], s
    tr = data["train"]
    tests = {s: data[s] for s in SETS}
    P, _, L, H, D = tr["ext"].shape
    dr = json.load(open(Path("results/cpu/scaled") / f"diagnose_readouts_{MODEL}.json"))["tasks"]["inj_vs_ctl"]
    res = {"model": MODEL, "n_train": P, "k_pca": 9, "layers": {}}
    for l in range(L):
        # per-head PCA on the training prompts (three conditions), applied unchanged to every set
        comps, means = [], []
        for h in range(H):
            X = tr["ext"][:, :, l, h].reshape(-1, D)
            mu = X.mean(0)
            _, _, Vt = np.linalg.svd(X - mu, full_matrices=False)
            comps.append(Vt[:9])
            means.append(mu)
        comps, means = np.stack(comps), np.stack(means)                      # [H, 9, D], [H, D]
        proj = lambda d, l=l: np.einsum("pchd,hkd->pchk", d["ext"][:, :, l] - means[None, None], comps)
        r9, _ = fit_auc(tr, tests, proj, CTL)
        rn, _ = fit_auc(tr, tests, lambda d, l=l: np.linalg.norm(d["ext"][:, :, l], axis=-1), CTL)
        res["layers"][str(l)] = {"ext9": r9, "norm": rn, "attn": dr[f"attn_{l}"]}
        print(l, "ext9", r9, "norm", rn, "attn", dr[f"attn_{l}"], f"{time.time() - t0:.0f}s", flush=True)
    keys = ("train_cv",) + SETS
    lay = res["layers"]
    res["summary"] = {
        "ext9_minus_attn_min": min(lay[str(l)]["ext9"][s] - lay[str(l)]["attn"][s] for l in range(L) for s in keys),
        "ext9_beats_attn_layers": {s: sum(lay[str(l)]["ext9"][s] > lay[str(l)]["attn"][s] for l in range(L)) for s in keys},
        "norm_minus_attn_max": max(lay[str(l)]["norm"][s] - lay[str(l)]["attn"][s] for l in range(L) for s in keys),
        "norm_not_above_attn_layers": {s: sum(lay[str(l)]["norm"][s] <= lay[str(l)]["attn"][s] for l in range(L))
                                       for s in keys}}
    res["seconds"] = round(time.time() - t0)
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res["summary"], indent=1))


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    main()
