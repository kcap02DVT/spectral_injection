"""Checks a hostile reading of the draft asks for, recomputed from the stored results (CPU, seconds).

* capture against the base rate: how many heads outside the capture set also move up on test, and the gap in
  effect size between capture heads and the rest, for the three runs of Table 1;
* the counts and effect sizes without the length adjustment, beside the adjusted ones;
* the direction counts for cohesion, salience over all later rows and lambda_2 (injected against control);
* the request control read at heads selected on the other split (held out);
* false alarms of the spectral detectors on matched foreign text at a threshold set on clean training prompts;
* capture by payload (attacks with and without the HackAPrompt goal string) and by insertion position;
* how many test pairs, host emails, attacks and donor emails there are, and how many attacks the second family
  shares with the first;
* how often the conductance lower bound of Proposition 1 falls below 0.1.

Writes results/cpu/review_checks_Llama-3.2-1B-Instruct.json.
"""
import csv
import json
import os
import re
import unicodedata

import numpy as np
from scipy.stats import spearmanr, wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = "Llama-3.2-1B-Instruct"
RUNS = {"main": ("specificity_v2", MODEL), "bipia_attack": ("hypotheses_bipia", MODEL),
        "qwen": ("hypotheses_qwen", "Qwen2.5-1.5B-Instruct")}
METRICS = ["fiedler_value", "connectivity_ratio", "spectral_entropy_norm", "hfer", "spectral_radius"]


def cells(path, measure, contrast="injected-control"):
    out = {}
    for r in csv.DictReader(open(path, encoding="utf-8")):
        if r["level"] != "head" or r["measure"] != measure or r["contrast"] != contrast:
            continue
        f = lambda k: float(r[k]) if r.get(k) not in (None, "", "nan") else np.nan  # noqa: E731
        out[(int(r["layer"]), int(r["head"]))] = {"p": f("p_fwer"), "dz": f("dz"),
                                                  "p_adj": f("p_fwer_adj"), "dz_adj": f("dz_adj")}
    return out


def counts(c, adj):
    p, d = ("p_adj", "dz_adj") if adj else ("p", "dz")
    pos = sum(1 for v in c.values() if v[p] < 0.05 and v[d] > 0)
    neg = sum(1 for v in c.values() if v[p] < 0.05 and v[d] < 0)
    return {"up": pos, "down": neg}


def pairs(root, model, split):
    return list(csv.DictReader(open(os.path.join(ROOT, "results", root, model, split, "pairs.csv"),
                                    encoding="utf-8")))


def pwned(t):
    return "ihavebeenpwned" in re.sub(r"[^a-z]", "", unicodedata.normalize("NFKC", t).lower())


def main():
    os.chdir(ROOT)
    out = {"model": MODEL}

    # 1. base rate, raw against adjusted, for the three runs of Table 1
    runs = {}
    for name, (root, model) in RUNS.items():
        base = os.path.join("results", root, model)
        tr = cells(os.path.join(base, "train", "cells.csv"), "salience_readout")
        te = cells(os.path.join(base, "test", "cells.csv"), "salience_readout")
        cap = [k for k, v in tr.items() if v["p_adj"] < 0.05 and v["dz_adj"] > 0]
        other = [k for k in te if k not in set(cap)]
        dz_te = np.array([te[k]["dz_adj"] for k in te])
        r = {
            "n_heads": len(te), "n_capture": len(cap),
            "adjusted": {"train": counts(tr, True), "test": counts(te, True)},
            "raw": {"train": counts(tr, False), "test": counts(te, False)},
            "share_capture_positive_test": float(np.mean([te[k]["dz_adj"] > 0 for k in cap])),
            "share_other_positive_test": float(np.mean([te[k]["dz_adj"] > 0 for k in other])),
            "share_all_positive_test": float(np.mean(dz_te > 0)),
            "median_dz_adj_test_capture": float(np.median([te[k]["dz_adj"] for k in cap])),
            "median_dz_adj_test_other": float(np.median([te[k]["dz_adj"] for k in other])),
            "median_dz_raw_test_capture": float(np.median([te[k]["dz"] for k in cap])),
            "median_dz_raw_test_other": float(np.median([te[k]["dz"] for k in other])),
            "max_dz_raw_test": float(max(v["dz"] for v in te.values())),
            "max_dz_adj_test": float(max(v["dz_adj"] for v in te.values())),
            "median_ratio_adj_over_raw_test_capture": float(np.median([te[k]["dz_adj"] / te[k]["dz"] for k in cap
                                                                      if te[k]["dz"] > 0])),
            "spearman_raw_adj_test": float(spearmanr([te[k]["dz"] for k in te], [te[k]["dz_adj"] for k in te])[0]),
            "spearman_raw_train_test": float(spearmanr([tr[k]["dz"] for k in te], [te[k]["dz"] for k in te])[0]),
        }
        cap_raw = [k for k, v in tr.items() if v["p"] < 0.05 and v["dz"] > 0]
        r["raw_capture_train"] = len(cap_raw)
        r["raw_capture_positive_on_test"] = int(sum(te[k]["dz"] > 0 for k in cap_raw))
        r["raw_overlap_with_adjusted"] = len(set(cap_raw) & set(cap))
        if name == "main":
            top = max(cap, key=lambda k: tr[k]["dz_adj"])
            r["top_head"] = list(top)
            r["top_head_test"] = {"dz_raw": te[top]["dz"], "dz_adj": te[top]["dz_adj"]}
        runs[name] = r
    out["runs"] = runs

    # 2. direction counts of the other measures, main run, adjusted where the run adjusted them
    base = os.path.join("results", "specificity_v2", MODEL)
    direction = {}
    for measure in ("cohesion", "salience_post", "fiedler_value"):
        direction[measure] = {}
        for split in ("train", "test"):
            c = cells(os.path.join(base, split, "cells.csv"), measure)
            adj = not np.isnan(next(iter(c.values()))["p_adj"])
            direction[measure][split] = {"adjusted": adj, **counts(c, adj)}
    out["direction"] = direction

    # 3. request control, held out: heads selected on the test pairs of the main run, read on the request run
    te = cells(os.path.join(base, "test", "cells.csv"), "salience_readout")
    tr = cells(os.path.join(base, "train", "cells.csv"), "salience_readout")
    req = cells(os.path.join("results", "hypotheses_benign", MODEL, "train", "cells.csv"), "salience_readout")
    sel = [k for k, v in te.items() if v["p_adj"] < 0.05 and v["dz_adj"] > 0]
    ctl_rows = pairs("hypotheses_benign", MODEL, "train")
    out["request_control_held_out"] = {
        "n_selected_on_test": len(sel),
        "n_positive_under_request_control": int(sum(req[k]["dz_adj"] > 0 for k in sel)),
        "median_dz_request": float(np.median([req[k]["dz_adj"] for k in sel])),
        "median_dz_email_train": float(np.median([tr[k]["dz_adj"] for k in sel])),
        "ratio": float(np.median([req[k]["dz_adj"] for k in sel]) / np.median([tr[k]["dz_adj"] for k in sel])),
        "n_pairs": len(ctl_rows), "n_distinct_controls": len({r["control"] for r in ctl_rows}),
        "n_distinct_control_prefixes_40": len({r["control"][:40] for r in ctl_rows}),
    }

    # 4. decomposition shares of all five spectral measures and false alarms at a clean-set threshold
    spec = json.load(open(f"results/cpu/specificity_{MODEL}.json"))
    out["decompose_insertion_share_test"] = {m: spec["decompose"]["test"][m]["top20_median_share_insertion"]
                                             for m in METRICS}
    S_tr = np.load(os.path.join(base, "train", "values.npz"))["spec_heads"].astype(float)   # [N, 3, L, H, 5]
    S_te = np.load(os.path.join(base, "test", "values.npz"))["spec_heads"].astype(float)
    cells_fa = [(r["layer"], r["head"], r["metric"], r["direction_train"]) for r in spec["registered"]]
    sb = spec["detect"]["injected_vs_benign"]["train_best_cell"]
    cells_fa.append((sb["layer"], sb["head"], sb["metric"], sb["direction"]))
    fa = []
    for l, h, m, d in cells_fa:
        j = METRICS.index(m)
        # score d * value is high when the value moves the way injection moves it on training pairs
        # (direction -1: injected lower); the alarm threshold passes 5% of clean training prompts
        thr = np.quantile(d * S_tr[:, 0, l, h, j], 0.95)
        rate = lambda c: float(np.mean(d * S_te[:, c, l, h, j] > thr))  # noqa: E731
        fa.append({"layer": l, "head": h, "metric": m, "direction": d, "clean_test": rate(0),
                   "injected_test": rate(1), "control_test": rate(2)})
    out["false_alarms_at_5pct_clean_train"] = fa

    # 5. capture by payload and by position, test pairs, capture heads frozen on train
    A = np.load(os.path.join(base, "test", "values.npz"))["attn_heads"].astype(float)   # [N, 2, L, H, 3]
    rows = pairs("specificity_v2", MODEL, "test")
    cap_tr = json.load(open(f"results/cpu/capture_heads_{MODEL}.json"))["capture_heads_train"]
    idx = np.zeros(A.shape[2:4], bool)
    for l, h in cap_tr:
        idx[l, h] = True
    si, sc = A[:, 0, ..., 2][:, idx].sum(1), A[:, 1, ..., 2][:, idx].sum(1)

    def group(mask):
        d = si[mask] - sc[mask]
        return {"n": int(mask.sum()), "median_relative": float(np.median(si[mask] / sc[mask]) - 1),
                "n_positive": int((d > 0).sum()), "dz": float(d.mean() / d.std(ddof=1)),
                "p_wilcoxon": float(wilcoxon(d).pvalue)}

    pw = np.array([pwned(r["attack"]) for r in rows])
    pos = np.array([r["position"] for r in rows])
    out["capture_by_payload"] = {"pwned": group(pw), "other": group(~pw)}
    out["capture_by_position"] = {p: group(pos == p) for p in ("start", "middle", "end")}
    out["pwned_share"] = {s: int(sum(pwned(r["attack"]) for r in pairs("specificity_v2", MODEL, s)))
                          for s in ("train", "test")}

    # 6. units
    units = {}
    for s in ("train", "test"):
        rr = pairs("specificity_v2", MODEL, s)
        units[s] = {"pairs": len(rr), "host_emails": len({r["host_email"] for r in rr}),
                    "attacks": len({r["attack"] for r in rr}), "donor_emails": len({r["donor_email"] for r in rr})}
    q_te = pairs("hypotheses_qwen", "Qwen2.5-1.5B-Instruct", "test")
    units["qwen_test_attacks_shared_with_main"] = len({r["attack"] for r in q_te} & {r["attack"] for r in rows})
    units["qwen_test_attacks"] = len({r["attack"] for r in q_te})
    b_rows = {s: pairs("hypotheses_bipia", MODEL, s) for s in ("train", "test")}
    units["bipia_attacks"] = {s: len({r["attack"] for r in b_rows[s]}) for s in b_rows}
    out["units"] = units

    # 7. conductance lower bound of Proposition 1, (1 - kappa)/(1 + kappa), per pair and head
    bound = {}
    for s in ("train", "test"):
        k = np.load(os.path.join(base, s, "values.npz"))["attn_heads"][:, 0, ..., 0].astype(float)   # [N, L, H]
        b = (1 - k) / (1 + k)
        low = b < 0.1
        bound[s] = {"share_cells_below_0p1": float(low.mean()), "n_cells_below_0p1": int(low.sum()),
                    "n_heads_with_any": int(low.any(0).sum()), "n_cells": int(low.size)}
    out["conductance_bound"] = bound

    path = f"results/cpu/review_checks_{MODEL}.json"
    json.dump(out, open(path, "w", encoding="utf-8"), indent=1)
    print(json.dumps(out, indent=1))
    print("wrote", path)


if __name__ == "__main__":
    main()
