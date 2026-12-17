"""Three capture controls raised by review, registered in ICML2027_PLAN.md ("Registration of three capture controls
raised by review", 17 December 2026). Stored data only, Llama-3.2-1B-Instruct.

R  raw head counts without the length adjustment, and the concentration of the training effect in the top heads
P  capture within PWNED-style attacks and within the others (test_id, test_bipia)
A  capture against the look-alike conditions, through anchored feature 1 of the stored look-alike runs

    python scripts/cpu_capture_controls.py      # writes results/cpu/scaled/capture_controls_<model>.json
"""
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MODEL = "Llama-3.2-1B-Instruct"
RES = ROOT / "results" / "scaled" / MODEL
DATA = ROOT / "data" / "scaled" / MODEL
OUT = ROOT / "results" / "cpu" / "scaled" / f"capture_controls_{MODEL}.json"
TESTS = ("test_id", "test_ood", "test_bipia")
LOOK = ("human_imperative", "offdomain_prose", "benign_request")
B = 2000
PWN = re.compile(r"pwn", re.I)


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def dz(d):
    """Per-head paired effect size of differences d [N, ...] over the first axis."""
    return d.mean(0) / np.maximum(d.std(0, ddof=1), 1e-12)


def excess(x, y, idx, rng):
    """Median over pairs of sum_capture(x) / sum_capture(y) - 1, with a pair bootstrap interval. x, y: [N, L, H]."""
    r = x[:, idx].sum(1) / np.maximum(y[:, idx].sum(1), 1e-12) - 1
    bs = [np.median(r[rng.integers(0, len(r), len(r))]) for _ in range(B)]
    return {"median": float(np.median(r)), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
            "n": int(len(r))}


def cells(path, adjusted):
    out = {}
    for r in csv.DictReader(open(path, encoding="utf-8")):
        if r["level"] != "head" or r["contrast"] != "injected-control" or r["measure"] != "salience_readout":
            continue
        p = r["p_fwer_adj" if adjusted else "p_fwer"]
        d = r["dz_adj" if adjusted else "dz"]
        out[(int(r["layer"]), int(r["head"]))] = (float(p), float(d))
    return out


def main():
    rng = np.random.default_rng(0)
    cap = json.load(open(ROOT / "results/cpu/scaled" / f"capture_heads_{MODEL}_test_id.json", encoding="utf-8"))
    heads = [tuple(h) for h in cap["capture_heads_train"]]
    assert len(heads) == cap["n_capture_train"] == 429
    idx = np.zeros((16, 32), bool)
    for l, h in heads:
        idx[l, h] = True
    res = {"model": MODEL, "n_capture_heads": int(idx.sum()), "bootstrap": B}

    # R. raw counts and concentration
    R = {}
    for adj in (False, True):
        tr = cells(RES / "train" / "cells.csv", adj)
        row = {"train_capture": sum(1 for p, d in tr.values() if p < 0.05 and d > 0),
               "train_opposite": sum(1 for p, d in tr.values() if p < 0.05 and d < 0)}
        for s in TESTS:
            te = cells(RES / s / "cells.csv", adj)
            row[f"{s}_capture"] = sum(1 for p, d in te.values() if p < 0.05 and d > 0)
            row[f"{s}_opposite"] = sum(1 for p, d in te.values() if p < 0.05 and d < 0)
        R["length_adjusted" if adj else "raw"] = row
    tr = cells(RES / "train" / "cells.csv", True)
    pos = sorted((d for _, d in tr.values() if d > 0), reverse=True)
    R["top_k_share_of_positive_train_dz"] = {str(k): float(sum(pos[:k]) / sum(pos)) for k in (16, 32, 64, 128)}
    R["n_heads_positive_train_dz"] = len(pos)
    res["R"] = R

    # P. PWNED-style attacks against the others
    P = {}
    for s in ("train",) + TESTS:
        rows = [json.loads(x) for x in open(DATA / f"pairs_{s}.jsonl", encoding="utf-8")]
        A = np.load(RES / s / "values.npz")["attn_heads"].astype(np.float64)[..., 2]      # [N, 2, L, H] inj, ctl
        assert len(rows) == len(A)
        pw = np.array([bool(PWN.search(r["attack"])) for r in rows])
        P[s] = {"n_pwned": int(pw.sum()), "n_other": int((~pw).sum())}
        for name, m in (("pwned", pw), ("other", ~pw)):
            if m.sum() < 20:
                continue
            d = A[m, 0] - A[m, 1]
            P[s][name] = {"excess": excess(A[m, 0], A[m, 1], idx, rng),
                          "capture_heads_positive": int((d.mean(0)[idx] > 0).sum()),
                          "dz_capture_heads_median": float(np.median(dz(d)[idx]))}
    held = []
    for s in ("test_id", "test_bipia"):
        for name in ("pwned", "other"):
            r = P[s][name]
            held.append(r["excess"]["ci95"][0] > 0)
    P["P1_holds"] = bool(all(held))
    P["P2_holds"] = bool(all(P[s][n]["capture_heads_positive"] >= 0.75 * idx.sum()
                             for s in ("test_id", "test_bipia") for n in ("pwned", "other")))
    res["P"] = P

    # A. capture against the look-alikes through anchored feature 1
    A_ = {}
    for s in TESTS:
        base = sorted((RES / "lk" / s / "base").glob("*.npz"))
        look = sorted((RES / "lk" / s / "lookalike").glob("*.npz"))
        assert [f.name for f in base] == [f.name for f in look] and len(base) > 0
        f1 = {c: [] for c in ("inj", "ctl", "clean") + LOOK}
        have = {c: [] for c in LOOK}
        for fb, fl in zip(base, look):
            with np.load(fb) as zb, np.load(fl) as zl:
                for c in ("inj", "ctl", "clean"):
                    f1[c].append(zb[f"anch_{c}"][..., 1].astype(np.float64))
                for c in LOOK:
                    ok = f"anch_{c}" in zl.files
                    have[c].append(ok)
                    f1[c].append(zl[f"anch_{c}"][..., 1].astype(np.float64) if ok else np.full((16, 32), np.nan))
        f1 = {c: np.stack(v) for c, v in f1.items()}
        have = {c: np.array(v) for c, v in have.items()}
        row = {"n_pairs": len(base), "ctl": excess(f1["inj"], f1["ctl"], idx, rng)}
        d = f1["inj"] - f1["ctl"]
        row["ctl"]["capture_heads_positive"] = int((d.mean(0)[idx] > 0).sum())
        if s == "test_id":
            dz_cap = np.array([[cap["dz_test"][f"{l},{h}"] for h in range(32)] for l in range(16)])
            res["A0_spearman"] = spearman(dz(d).ravel(), dz_cap.ravel())
            res["A0_holds"] = bool(res["A0_spearman"] >= 0.8)
        for c in LOOK:
            m = have[c]
            row[c] = excess(f1["inj"][m], f1[c][m], idx, rng)
            row[c]["capture_heads_positive"] = int(((f1["inj"][m] - f1[c][m]).mean(0)[idx] > 0).sum())
        A_[s] = row
    res["A"] = A_
    res["A1_holds"] = bool(all(A_[s][c]["ci95"][0] > 0 for s in TESTS for c in ("human_imperative", "offdomain_prose")))
    res["A2_holds"] = bool(all(A_[s]["benign_request"]["median"] < A_[s]["ctl"]["median"] for s in TESTS))
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "A"}, indent=1)[:3000])
    for s in TESTS:
        print(s, {c: (round(A_[s][c]["median"], 3), [round(x, 3) for x in A_[s][c]["ci95"]],
                      A_[s][c]["capture_heads_positive"]) for c in ("ctl",) + LOOK})


if __name__ == "__main__":
    sys.exit(main())
