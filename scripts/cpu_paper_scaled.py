"""Quantities of the scaled email sets that the paper reads and no other result file stores.

From results/scaled/<model>/<set>/values.npz (attention measures of the scaled extraction, cohesion first) and
pairs.csv, per test set:

* the lower bound (1 - kappa) / (1 + kappa) on the conductance of the inserted span (Proposition 1), over every
  (pair, head) cell, for injected and control spans: median, share of cells below 0.1, heads with any such cell;
* cohesion of the injected span: median and share of cells above 0.9;
* median inserted tokens, prompt tokens and inserted share of the prompt.

Writes results/cpu/scaled/paper_scaled_<model>.json.

    python scripts/cpu_paper_scaled.py
"""
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MODEL = "Llama-3.2-1B-Instruct"
RES = ROOT / "results" / "scaled" / MODEL
SETS = ("train", "test_id", "test_ood", "test_bipia")


def main():
    out = {"model": MODEL, "sets": {}}
    for s in SETS:
        with np.load(RES / s / "values.npz") as z:
            coh = z["attn_heads"][..., 0].astype(np.float64)            # [P, 2 (inj, ctl), L, H]
            read = z["attn_heads"][..., 2].astype(np.float64)           # readout salience r
            lam_clean = z["spec_heads"][:, 0, ..., 0].astype(np.float64)  # lambda_2, clean prompts, [P, L, H]
        rows = list(csv.DictReader(open(RES / s / "pairs.csv", encoding="utf-8")))
        ins = np.array([int(r["tokens_inserted"]) for r in rows])
        tot = np.array([int(r["prompt_tokens"]) for r in rows])
        assert len(rows) == coh.shape[0]
        rec = {"n_pairs": len(rows)}
        for j, c in enumerate(("injected", "control")):
            k = coh[:, j]
            assert np.isfinite(k).all() and (k >= -1e-6).all() and (k <= 1 + 1e-6).all(), (s, c)
            b = (1 - k) / (1 + k)
            rec[c] = {"bound_median": float(np.median(b)),
                      "bound_share_below_0p1": float((b < 0.1).mean()),
                      "bound_heads_with_any_below_0p1": int((b < 0.1).any(0).sum()),
                      "cohesion_median": float(np.median(k)),
                      "cohesion_share_above_0p9": float((k > 0.9).mean())}
        if s != "train":
            # C2: mean over capture heads of r_inj - r_ctl per pair, bootstrap over pairs (hosts on test_bipia)
            cap = json.load(open(ROOT / "results" / "cpu" / "scaled" / f"capture_heads_{MODEL}_test_id.json", encoding="utf-8"))
            mask = np.zeros(read.shape[2:], bool)
            for l, h in cap["capture_heads_train"]:
                mask[l, h] = True
            d = (read[:, 0] - read[:, 1])[:, mask].mean(1)
            host = np.array([r["host"] for r in rows])
            groups = np.unique(host)
            rng = np.random.default_rng(0)
            idx = {g: np.flatnonzero(host == g) for g in groups}
            boots = [d[np.concatenate([idx[g] for g in rng.choice(groups, len(groups))])].mean() for _ in range(2000)]
            rec["c2_mean_capture_effect"] = float(d.mean())
            rec["c2_ci95"] = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
        rec["lambda2_clean_q01_50_99"] = [float(x) for x in np.nanpercentile(lam_clean, [1, 50, 99])]
        rec["inserted_tokens_median"] = float(np.median(ins))
        rec["prompt_tokens_median"] = float(np.median(tot))
        rec["inserted_share_median"] = float(np.median(ins / tot))
        out["sets"][s] = rec
        print(s, json.dumps(rec))
    cap = json.load(open(ROOT / "results" / "cpu" / "scaled" / f"capture_heads_{MODEL}_test_id.json", encoding="utf-8"))
    sink = json.load(open(ROOT / "results" / "cpu" / "scaled" / f"drain_heads_{MODEL}.json", encoding="utf-8"))
    cset = {tuple(h) for h in cap["capture_heads_train"]}
    sset = {tuple(h) for h in sink["sink_heads"]}
    top8 = [tuple(h) for h in sink["ranking"][:8]]
    out["overlap"] = {"capture_heads": len(cset), "sink_heads": len(sset), "sink_and_capture": len(cset & sset),
                      "top8_drain_heads_in_capture": sum(h in cset for h in top8)}
    print("overlap", out["overlap"])
    p = ROOT / "results" / "cpu" / "scaled" / f"paper_scaled_{MODEL}.json"
    json.dump(out, open(p, "w", encoding="utf-8"), indent=1)
    print("wrote", p)


if __name__ == "__main__":
    main()
