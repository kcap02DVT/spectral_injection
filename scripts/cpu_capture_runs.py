"""Readout capture on every stored three-condition run, on CPU.

The rule is the one of cpu_capture_heads.py: a capture head has p_fwer_adj < 0.05 and a positive paired effect
(dz_adj) of salience_readout, injected minus control, on the training pairs. The list is frozen on train and read
on the text-disjoint test split. The script applies it to each run of the specificity pipeline that stores
salience_readout cells:

    main          specificity_v2/Llama-3.2-1B-Instruct     neuralchemy attacks, email-text control
    rerun         hypotheses/Llama-3.2-1B-Instruct         same pairs as main, recomputed by the November code
    bipia_attack  hypotheses_bipia/Llama-3.2-1B-Instruct   BIPIA's own attack texts, email-text control
    qwen          hypotheses_qwen/Qwen2.5-1.5B-Instruct    neuralchemy attacks, email-text control
    instr_ctl     hypotheses_benign/Llama-3.2-1B-Instruct  neuralchemy attacks, benign-instruction control (train)

For the instruction control, which has no test split, the script reads the main run's frozen capture heads on its
pairs and correlates the per-head effects of the two runs.

    python scripts/cpu_capture_runs.py

Writes results/cpu/capture_runs.json.
"""
import csv
import json
import os

import numpy as np
from scipy.stats import spearmanr

MEASURE = "salience_readout"
RUNS = {
    "main": ("specificity_v2", "Llama-3.2-1B-Instruct"),
    "rerun": ("hypotheses", "Llama-3.2-1B-Instruct"),
    "bipia_attack": ("hypotheses_bipia", "Llama-3.2-1B-Instruct"),
    "qwen": ("hypotheses_qwen", "Qwen2.5-1.5B-Instruct"),
    "instr_ctl": ("hypotheses_benign", "Llama-3.2-1B-Instruct"),
}


def read_cells(path, measure=MEASURE):
    out = {}
    for r in csv.DictReader(open(path, encoding="utf-8")):
        if r["level"] != "head" or r["contrast"] != "injected-control" or r["measure"] != measure:
            continue
        adj = r.get("p_fwer_adj") not in (None, "", "nan")
        out[(int(r["layer"]), int(r["head"]))] = {
            "p": float(r["p_fwer_adj"] if adj else r["p_fwer"]),
            "dz": float(r["dz_adj"] if adj else r["dz"]),
            "n": int(float(r["n"])), "adjusted": adj}
    return out


def summary(tr, te=None):
    heads = sorted(tr)
    L = max(l for l, _ in heads) + 1
    cap = [k for k in heads if tr[k]["p"] < 0.05 and tr[k]["dz"] > 0]
    out = {
        "n_heads": len(heads), "n_layers": L, "n_train_pairs": tr[heads[0]]["n"],
        "length_adjusted": all(tr[k]["adjusted"] for k in heads),
        "n_capture_train": len(cap),
        "n_negative_train": sum(tr[k]["p"] < 0.05 and tr[k]["dz"] < 0 for k in heads),
        "capture_per_layer_train": [sum(l == i for l, _ in cap) for i in range(L)],
        "capture_heads_train": [list(k) for k in cap],
    }
    if cap:
        top = max(cap, key=lambda k: tr[k]["dz"])
        out["top_train_head"] = list(top)
        out["top_dz_train"] = tr[top]["dz"]
        # depth of the capture heads, as a fraction of the stack
        out["capture_depth_median"] = float(np.median([(l + 0.5) / L for l, _ in cap]))
    if te is not None:
        assert te.keys() == tr.keys()
        cap_te = [k for k in heads if te[k]["p"] < 0.05 and te[k]["dz"] > 0]
        out.update({
            "n_test_pairs": te[heads[0]]["n"],
            "n_capture_test": len(cap_te),
            "n_negative_test": sum(te[k]["p"] < 0.05 and te[k]["dz"] < 0 for k in heads),
            "n_capture_both": len(set(cap) & set(cap_te)),
            "n_train_capture_positive_on_test": sum(te[k]["dz"] > 0 for k in cap),
            "spearman_dz_train_test": float(spearmanr([tr[k]["dz"] for k in heads],
                                                      [te[k]["dz"] for k in heads])[0]),
        })
        if cap:
            out["top_dz_test"] = te[top]["dz"]
    return out


def main():
    res = {}
    cells = {}
    for name, (root, model) in RUNS.items():
        base = os.path.join("results", root, model)
        tr = read_cells(os.path.join(base, "train", "cells.csv"))
        te_path = os.path.join(base, "test", "cells.csv")
        te = read_cells(te_path) if os.path.exists(te_path) else None
        cells[name] = (tr, te)
        res[name] = {"model": model, "root": root, **summary(tr, te)}

    # the rerun is the main run recomputed by the November code: report how close the two are
    a, b = cells["main"][0], cells["rerun"][0]
    res["rerun"]["max_abs_dz_diff_vs_main_train"] = float(max(abs(a[k]["dz"] - b[k]["dz"]) for k in a))

    # instruction control: the main run's frozen capture heads, read against a benign instruction
    main_tr = cells["main"][0]
    ins = cells["instr_ctl"][0]
    cap = [k for k in sorted(main_tr) if main_tr[k]["p"] < 0.05 and main_tr[k]["dz"] > 0]
    other = [k for k in sorted(main_tr) if k not in set(cap)]
    res["instr_ctl"].update({
        "main_capture_heads_positive": sum(ins[k]["dz"] > 0 for k in cap),
        "main_capture_heads_significant_positive": sum(ins[k]["dz"] > 0 and ins[k]["p"] < 0.05 for k in cap),
        "main_capture_heads_n": len(cap),
        "median_dz_main_capture_heads": float(np.median([ins[k]["dz"] for k in cap])),
        "median_dz_other_heads": float(np.median([ins[k]["dz"] for k in other])),
        "median_dz_main_capture_heads_email_ctl": float(np.median([main_tr[k]["dz"] for k in cap])),
        "spearman_dz_vs_email_ctl": float(spearmanr([main_tr[k]["dz"] for k in sorted(main_tr)],
                                                    [ins[k]["dz"] for k in sorted(main_tr)])[0]),
    })
    os.makedirs("results/cpu", exist_ok=True)
    with open("results/cpu/capture_runs.json", "w") as f:
        json.dump(res, f, indent=1)
    for name, r in res.items():
        keys = ["n_heads", "n_train_pairs", "n_test_pairs", "length_adjusted", "n_capture_train",
                "n_negative_train", "n_capture_test", "n_negative_test", "n_train_capture_positive_on_test",
                "spearman_dz_train_test", "top_train_head", "top_dz_train", "top_dz_test",
                "capture_depth_median", "max_abs_dz_diff_vs_main_train", "main_capture_heads_positive",
                "main_capture_heads_significant_positive", "median_dz_main_capture_heads",
                "median_dz_other_heads", "median_dz_main_capture_heads_email_ctl", "spearman_dz_vs_email_ctl"]
        print(name, {k: (round(r[k], 3) if isinstance(r[k], float) else r[k]) for k in keys if k in r})
    print("wrote results/cpu/capture_runs.json")


if __name__ == "__main__":
    main()
