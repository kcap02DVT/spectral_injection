"""Score Run 4, capture against look-alike text (ICML2027_PLAN.md, second amendment of 22 December 2026: L1, L2).

Reads the capture-mode outputs of scripts/cpu_lookalike_extract.py (<lk-dir>/<set>/capture/<i>.npz, keys attn_<c>
[L, H, 3] with c in inj, ctl, human_imperative, benign_request, offdomain_prose; index 2 is the readout salience).
Per pair and condition, S_c is the readout salience summed over the 429 training capture heads and the relative excess
is S_inj / S_c - 1. A look-alike condition whose match was not exact is absent from the file and skipped.

- L1. Against human_imperative and against offdomain_prose, the median excess is at least half the median excess
  against foreign email text (ctl), on each test set.
- L2. Against benign_request, the median excess is smaller than against ctl, on each test set.

Check: the median excess against ctl must reproduce median_pair_relative_increase_capture_heads_test of
results/cpu/scaled/capture_heads_<model>_<set>.json within 0.01 (same prompts, same heads, a new forward pass).

    python scripts/score_run4.py
"""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LOOK = ("human_imperative", "benign_request", "offdomain_prose")


def boot_median(x, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    m = np.median(x[rng.integers(0, len(x), (n, len(x)))], axis=1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Llama-3.2-1B-Instruct")
    ap.add_argument("--sets", nargs="+", default=["test_id", "test_ood", "test_bipia"])
    ap.add_argument("--lk-dir", default=None)
    args = ap.parse_args()
    lk = Path(args.lk_dir) if args.lk_dir else ROOT / "results" / "scaled" / args.model / "lk"
    out, holds = {"model": args.model, "sets": {}}, {"L1": True, "L2": True}
    for s in args.sets:
        ref = json.load(open(ROOT / "results" / "cpu" / "scaled" / f"capture_heads_{args.model}_{s}.json"))
        heads = [tuple(h) for h in ref["capture_heads_train"]]
        assert len(heads) == ref["n_capture_train"]
        files = sorted((lk / s / "capture").glob("*.npz"))
        assert len(files) == ref["n_test_pairs"], (s, len(files), ref["n_test_pairs"])
        rel = {c: [] for c in ("ctl",) + LOOK}
        for f in files:
            d = np.load(f)
            A = {k[5:]: d[k] for k in d.files if k.startswith("attn_")}
            idx = np.zeros(A["inj"].shape[:2], bool)
            for l, h in heads:
                idx[l, h] = True
            S = {c: float(a[..., 2][idx].sum()) for c, a in A.items()}
            for c in rel:
                if c in S:
                    rel[c].append(S["inj"] / S[c] - 1)
        rel = {c: np.asarray(v) for c, v in rel.items()}
        med = {c: float(np.median(v)) for c, v in rel.items() if len(v)}
        chk = abs(med["ctl"] - ref["median_pair_relative_increase_capture_heads_test"])
        l1 = all(med[c] >= 0.5 * med["ctl"] for c in ("human_imperative", "offdomain_prose"))
        l2 = med["benign_request"] < med["ctl"]
        holds["L1"] &= l1
        holds["L2"] &= l2
        out["sets"][s] = {
            "n": {c: int(len(v)) for c, v in rel.items()},
            "median_excess": med,
            "ci95_median_excess": {c: boot_median(v) for c, v in rel.items() if len(v)},
            "ratio_to_ctl": {c: med[c] / med["ctl"] for c in LOOK},
            "share_pairs_inj_above": {c: float((v > 0).mean()) for c, v in rel.items() if len(v)},
            "check_ctl_vs_stored": {"stored": ref["median_pair_relative_increase_capture_heads_test"],
                                    "abs_diff": chk, "ok": bool(chk < 0.01)},
            "L1": bool(l1), "L2": bool(l2)}
        print(s, {c: round(m, 3) for c, m in med.items()}, "check", round(chk, 4), "L1", l1, "L2", l2)
    out.update(holds)
    p = ROOT / "results" / "cpu" / "scaled" / f"run4_lookalike_capture_{args.model}.json"
    json.dump(out, open(p, "w"), indent=1)
    print("L1", holds["L1"], "L2", holds["L2"], "->", p)


if __name__ == "__main__":
    main()
