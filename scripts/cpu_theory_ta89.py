"""TA8 and TA9 (ICML2027_PLAN.md, fifth amendment of 23 December 2026): the position channels of the clip excess on
Llama-3.2-1B-Instruct, from the stored arrays of the scaled extraction. CPU, seconds.

extra.npz holds clip [P, 3, L, H] (clean, injected, control: clip excess over the external content at the scaled
thresholds) and clipspan [P, 2, L, H] (injected, control: its part over the inserted span). Each is summed over the 429
training capture heads. The host part is clip - clipspan.

  TA8  (host_inj - host_ctl) / host_ctl has a positive median at start and a negative median at end, and
       host_inj > host_ctl in >= 0.60 of start pairs and <= 0.40 of end pairs, on test_id and test_bipia.
  TA9  median(total_inj - total_ctl) / median(span_inj) is < 0.5 at end and > 0.6 at start and middle, on both sets.

    python scripts/cpu_theory_ta89.py
-> results/cpu/scaled/theory_ta89_<model>.json (training values beside the test values)
"""
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MODEL = "Llama-3.2-1B-Instruct"
POS = ("start", "middle", "end")


def main():
    heads = json.load(open(ROOT / f"results/cpu/scaled/capture_heads_{MODEL}_test_id.json"))["capture_heads_train"]
    assert len(heads) == 429
    res = {"model": MODEL, "sets": {}}
    ok8, ok9 = True, True
    for s in ("train", "test_id", "test_bipia"):
        d = np.load(ROOT / f"results/scaled/{MODEL}/{s}/extra.npz")
        idx = np.zeros(d["clip"].shape[2:], bool)
        for l, h in heads:
            idx[l, h] = True
        tot = d["clip"][..., idx].sum(-1).astype(np.float64)        # [P, 3]
        span = d["clipspan"][..., idx].sum(-1).astype(np.float64)   # [P, 2]
        host_i, host_c = tot[:, 1] - span[:, 0], tot[:, 2] - span[:, 1]
        pos = np.array([r["position"] for r in csv.DictReader(open(ROOT / f"results/scaled/{MODEL}/{s}/pairs.csv",
                                                                     encoding="utf-8"))])
        assert len(pos) == len(tot), (s, len(pos), len(tot))
        out = {}
        for p in POS:
            m = pos == p
            rel = (host_i[m] - host_c[m]) / host_c[m]
            out[p] = {"n": int(m.sum()), "host_rel_median": float(np.median(rel)),
                      "host_inj_above_share": float((host_i[m] > host_c[m]).mean()),
                      "drain_ratio": float(np.median(tot[m, 1] - tot[m, 2]) / np.median(span[m, 0]))}
        t8 = (out["start"]["host_rel_median"] > 0 and out["end"]["host_rel_median"] < 0
              and out["start"]["host_inj_above_share"] >= 0.60 and out["end"]["host_inj_above_share"] <= 0.40)
        t9 = out["end"]["drain_ratio"] < 0.5 and out["start"]["drain_ratio"] > 0.6 and out["middle"]["drain_ratio"] > 0.6
        out["TA8"], out["TA9"] = bool(t8), bool(t9)
        if s != "train":
            ok8 &= t8
            ok9 &= t9
        res["sets"][s] = out
        print(s, json.dumps(out))
    res["TA8"], res["TA9"] = bool(ok8), bool(ok9)
    p = ROOT / f"results/cpu/scaled/theory_ta89_{MODEL}.json"
    json.dump(res, open(p, "w"), indent=1)
    print("TA8", ok8, "TA9", ok9, "->", p)


if __name__ == "__main__":
    main()
