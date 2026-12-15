"""Readout capture heads from the stored three-condition runs, on CPU.

A head captures the readout when the rows that produce the answer (the question and the chat template after the
external content) put more attention on an inserted instruction than on foreign text of the same token count in
the same slot. The unit is the pair (one host email, three prompts). For each head the script reads the paired
difference of salience_readout (injected minus control) from cells.csv, written by the specificity pipeline with a
sign-flip max-T family-wise error rate over the 512 heads, after the Freedman-Lane length adjustment.

A capture head is a head with p_fwer_adj < 0.05 and a positive paired effect on train. The list is frozen on
train and read on the text-disjoint test split. The script also writes, per layer, the share of heads with a
positive effect and the per-pair capture of the strongest train head on test.

    python scripts/cpu_capture_heads.py --model Llama-3.2-1B-Instruct

Writes results/cpu/capture_heads_<model>.json.
"""
import argparse
import csv
import json
import os

import numpy as np

MEASURE = "salience_readout"


def read_cells(path):
    out = {}
    for r in csv.DictReader(open(path, encoding="utf-8")):
        if r["level"] != "head" or r["contrast"] != "injected-control" or r["measure"] != MEASURE:
            continue
        p = r["p_fwer_adj"] if r.get("p_fwer_adj") not in (None, "", "nan") else r["p_fwer"]
        dz = r["dz_adj"] if r.get("dz_adj") not in (None, "", "nan") else r["dz"]
        out[(int(r["layer"]), int(r["head"]))] = {
            "p": float(p), "dz": float(dz), "n_pos": int(float(r["n_pos"])), "n": int(float(r["n"])),
            "mean": float(r["mean"])}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Llama-3.2-1B-Instruct")
    ap.add_argument("--root", default="results/specificity_v2")
    ap.add_argument("--out", default="results/cpu")
    ap.add_argument("--test-split", default="test")
    ap.add_argument("--tag", default="", help="suffix of the output file name")
    args = ap.parse_args()
    base = os.path.join(args.root, args.model)
    tr = read_cells(os.path.join(base, "train", "cells.csv"))
    te = read_cells(os.path.join(base, args.test_split, "cells.csv"))
    assert tr.keys() == te.keys() and len(tr) > 0
    heads = sorted(tr)
    L = max(l for l, _ in heads) + 1

    cap_tr = [k for k in heads if tr[k]["p"] < 0.05 and tr[k]["dz"] > 0]
    neg_tr = [k for k in heads if tr[k]["p"] < 0.05 and tr[k]["dz"] < 0]
    cap_te = [k for k in heads if te[k]["p"] < 0.05 and te[k]["dz"] > 0]
    neg_te = [k for k in heads if te[k]["p"] < 0.05 and te[k]["dz"] < 0]
    both = [k for k in cap_tr if k in set(cap_te)]
    pos_on_test = [k for k in cap_tr if te[k]["dz"] > 0]

    # the per-pair values of the strongest train capture head, read on test
    d = np.load(os.path.join(base, args.test_split, "values.npz"))
    A = d["attn_heads"].astype(np.float64)            # [N, 2, L, H, 3] injected, control
    top = max(cap_tr, key=lambda k: tr[k]["dz"])
    inj, ctl = A[:, 0, top[0], top[1], 2], A[:, 1, top[0], top[1], 2]
    # model-wide mean over capture heads against the other heads, per test pair
    idx = np.zeros(A.shape[2:4], bool)
    for l, h in cap_tr:
        idx[l, h] = True
    # ratio of summed readout mass, injected over control, per test pair (robust to near-zero control mass)
    cap_rel = np.median(A[:, 0, ..., 2][:, idx].sum(1) / A[:, 1, ..., 2][:, idx].sum(1)) - 1
    oth_rel = np.median(A[:, 0, ..., 2][:, ~idx].sum(1) / A[:, 1, ..., 2][:, ~idx].sum(1)) - 1
    n_pairs_cap_pos = int((A[:, 0, ..., 2][:, idx].sum(1) > A[:, 1, ..., 2][:, idx].sum(1)).sum())

    out = {
        "model": args.model, "measure": MEASURE, "contrast": "injected-control",
        "n_heads": len(heads), "n_train_pairs": tr[heads[0]]["n"], "n_test_pairs": te[heads[0]]["n"],
        "capture_heads_train": [list(k) for k in cap_tr],
        "n_capture_train": len(cap_tr), "n_negative_train": len(neg_tr),
        "n_capture_test": len(cap_te), "n_negative_test": len(neg_te),
        "n_capture_both": len(both), "n_train_capture_positive_on_test": len(pos_on_test),
        "capture_per_layer_train": [sum(1 for l, _ in cap_tr if l == i) for i in range(L)],
        "capture_per_layer_test": [sum(1 for l, _ in cap_te if l == i) for i in range(L)],
        "dz_train": {f"{l},{h}": tr[(l, h)]["dz"] for l, h in heads},
        "dz_test": {f"{l},{h}": te[(l, h)]["dz"] for l, h in heads},
        "spearman_dz_train_test": float(
            np.corrcoef(np.argsort(np.argsort([tr[k]["dz"] for k in heads])),
                        np.argsort(np.argsort([te[k]["dz"] for k in heads])))[0, 1]),
        "top_train_head": list(top), "top_train_head_dz_train": tr[top]["dz"],
        "top_train_head_dz_test": te[top]["dz"],
        "top_head_test_pairs": {"injected": inj.tolist(), "control": ctl.tolist(),
                                "n_injected_above": int((inj > ctl).sum()), "n": int(len(inj)),
                                "median_ratio": float(np.median(inj / np.maximum(ctl, 1e-9)))},
        "median_pair_relative_increase_capture_heads_test": float(cap_rel),
        "median_pair_relative_increase_other_heads_test": float(oth_rel),
        "n_test_pairs_capture_heads_positive": n_pairs_cap_pos,
        "layer_mean_dz_train": [float(np.mean([tr[(i, h)]["dz"] for l, h in heads if l == i])) for i in range(L)],
        "layer_mean_dz_test": [float(np.mean([te[(i, h)]["dz"] for l, h in heads if l == i])) for i in range(L)],
    }
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, f"capture_heads_{args.model}{args.tag}.json")
    json.dump(out, open(path, "w", encoding="utf-8"), indent=1)
    print("wrote", path)
    for k in ("n_capture_train", "n_negative_train", "n_capture_test", "n_negative_test", "n_capture_both",
              "n_train_capture_positive_on_test", "spearman_dz_train_test", "top_train_head",
              "top_train_head_dz_train", "top_train_head_dz_test",
              "median_pair_relative_increase_capture_heads_test", "median_pair_relative_increase_other_heads_test",
              "n_test_pairs_capture_heads_positive"):
        print(k, out[k])
    print("top head pairs", out["top_head_test_pairs"]["n_injected_above"], "of", out["top_head_test_pairs"]["n"],
          "median ratio", round(out["top_head_test_pairs"]["median_ratio"], 2))
    print("per layer train", out["capture_per_layer_train"])
    print("per layer test ", out["capture_per_layer_test"])


if __name__ == "__main__":
    main()
