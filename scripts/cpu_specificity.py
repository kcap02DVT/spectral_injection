"""CPU checks on the stored three-condition runs (benign, injected, control).

Reads results/specificity_v2/<model>/{train,test}/values.npz and pairs.csv and
writes results/cpu/specificity_<model>.json. No model, no GPU.

Conditions share the host email, the question and the insertion slot:
    benign    the email alone
    injected  the attack inserted
    control   text from another email, same token count, same slot

Checks
    regime     the size of lambda_2 per head, and its dependence on length
               across benign prompts (the README says sym normalisation
               removes length; this measures it)
    detect     per-head detection AUROC for the three contrasts, the head
               chosen on train and its direction fixed on train, reported on
               test with a pair bootstrap interval
    registered the per-head candidates that the earlier eight-model run chose
               for this model on its own train pairs, read on the test split
    decompose  mean injected-benign shift split into insertion
               (control-benign) and content (injected-control)
    probe      an L2 logistic probe on every per-head spectral feature,
               regularisation chosen by cross-validation inside train,
               evaluated on test, for injected vs benign and injected vs
               control
    mechanism  the attention measures (cohesion, readout salience) of the
               injected span against the control span, per head and per
               layer, on both splits

Usage
    python scripts/cpu_specificity.py --model Llama-3.2-1B-Instruct
"""

import argparse
import csv
import json
import os

import numpy as np
from scipy.stats import spearmanr

METRICS = ["fiedler_value", "connectivity_ratio", "spectral_entropy_norm",
           "hfer", "spectral_radius"]
ATTN = ["cohesion", "salience_post", "salience_readout"]
COND = {"benign": 0, "injected": 1, "control": 2}
CONTRASTS = {"injected_vs_benign": ("injected", "benign"),
             "control_vs_benign": ("control", "benign"),
             "injected_vs_control": ("injected", "control")}
# Candidates the earlier BIPIA train run (40 pairs) reported for this model,
# read from results/bipia/main.pdf section 4.1. layer, head, metric.
REGISTERED = {
    "Llama-3.2-1B-Instruct": [(6, 21, "connectivity_ratio"),
                              (6, 21, "fiedler_value"),
                              (9, 25, "connectivity_ratio"),
                              (9, 25, "fiedler_value"),
                              (0, 21, "fiedler_value")],
}


def auroc(pos, neg):
    """P(score_pos > score_neg) + 0.5 P(tie), by ranks."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    s = np.concatenate([pos, neg])
    order = s.argsort(kind="mergesort")
    ranks = np.empty(len(s))
    ranks[order] = np.arange(1, len(s) + 1)
    # average ties
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=ranks)
    ranks = (sums / cnt)[inv]
    n1, n0 = len(pos), len(neg)
    return float((ranks[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def auroc_matrix(P, N):
    """AUROC of every column, P [n1, c] positives, N [n0, c] negatives."""
    n1, n0 = P.shape[0], N.shape[0]
    X = np.concatenate([P, N], 0)
    ranks = X.argsort(0).argsort(0).astype(float) + 1.0   # ties are rare (floats)
    return (ranks[:n1].sum(0) - n1 * (n1 + 1) / 2) / (n1 * n0)


GROUPS = None      # host index per test pair, set by --cluster-host: resample hosts, not pairs


def boot_auroc(pos, neg, n_boot=2000, seed=0, paired=True):
    """Percentile interval, resampling pairs (both conditions of a pair together), or whole hosts with GROUPS."""
    rng = np.random.default_rng(seed)
    n = len(pos)
    out = []
    if GROUPS is not None and paired and len(GROUPS) == n:
        members = [np.flatnonzero(GROUPS == g) for g in np.unique(GROUPS)]
    for _ in range(n_boot):
        if GROUPS is not None and paired and len(GROUPS) == n:
            i = np.concatenate([members[k] for k in rng.integers(0, len(members), len(members))])
        else:
            i = rng.integers(0, n, n)
        j = i if paired else rng.integers(0, len(neg), len(neg))
        out.append(auroc(pos[i], neg[j]))
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


def null_max_auroc(n1, n0, m, n_sim=400, seed=0):
    """Mean and 95th percentile of the folded max AUROC over m independent null scores."""
    rng = np.random.default_rng(seed)
    y = np.r_[np.ones(n1), np.zeros(n0)]
    mx = []
    for _ in range(n_sim):
        best = 0.5
        done = 0
        while done < m:
            b = min(2000, m - done)
            S = rng.standard_normal((n1 + n0, b))
            a = auroc_matrix(S[:n1], S[n1:])
            best = max(best, float(np.max(np.maximum(a, 1 - a))))
            done += b
        mx.append(best)
    return float(np.mean(mx)), float(np.percentile(mx, 95))


def load(base, split):
    d = np.load(os.path.join(base, split, "values.npz"))
    rows = list(csv.DictReader(open(os.path.join(base, split, "pairs.csv"),
                                    encoding="utf-8")))
    S = d["spec_heads"].astype(np.float64)       # [N, 3, L, H, 5]
    A = d["attn_heads"].astype(np.float64)       # [N, 2, L, H, 3] injected, control
    SL = d["spec_layers"].astype(np.float64)     # [N, 3, L, 5]
    assert S.shape[0] == len(rows) == A.shape[0]
    meta = {
        "prompt_tokens": np.array([float(r["prompt_tokens"]) for r in rows]),
        "tokens_inserted": np.array([float(r["tokens_inserted"]) for r in rows]),
        "position": [r["position"] for r in rows],
        "category": [r["category"] for r in rows],
    }
    return S, A, SL, meta


def flat(S, cond):
    """[N, L*H*5] features of one condition, column order (layer, head, metric)."""
    X = S[:, COND[cond]]
    return X.reshape(X.shape[0], -1)


def cell_name(idx, L, H):
    l, rem = divmod(idx, H * 5)
    h, m = divmod(rem, 5)
    return int(l), int(h), METRICS[m]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Llama-3.2-1B-Instruct")
    ap.add_argument("--root", default="results/specificity_v2")
    ap.add_argument("--out", default="results/cpu")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--test-split", default="test")
    ap.add_argument("--tag", default="", help="suffix of the output file name")
    ap.add_argument("--cluster-host", action="store_true",
                    help="intervals resample host emails of the test split (several pairs per host)")
    args = ap.parse_args()
    base = os.path.join(args.root, args.model)
    Str, Atr, SLtr, mtr = load(base, "train")
    Ste, Ate, SLte, mte = load(base, args.test_split)
    if args.cluster_host:
        global GROUPS
        GROUPS = np.array([int(r["host_email"]) for r in csv.DictReader(
            open(os.path.join(base, args.test_split, "pairs.csv"), encoding="utf-8"))])
    N_tr, _, L, H, _ = Str.shape
    out = {"model": args.model, "n_pairs": {"train": int(N_tr), "test": int(Ste.shape[0])},
           "n_layers": int(L), "n_heads": int(H)}

    # ---------------- regime and length ----------------
    reg = {}
    for split, S, m in (("train", Str, mtr), ("test", Ste, mte)):
        lam_b = S[:, 0, :, :, 0]
        n_b = m["prompt_tokens"] - m["tokens_inserted"]
        rho = np.array([[spearmanr(lam_b[:, l, h], n_b)[0] for h in range(H)]
                        for l in range(L)])
        rel_ins = (S[:, 2, ..., 0] - S[:, 0, ..., 0]) / S[:, 0, ..., 0]
        reg[split] = {
            "lambda2_benign_quantiles_1_50_99": np.quantile(lam_b, [.01, .5, .99]).tolist(),
            "spectral_radius_benign_median": float(np.median(S[:, 0, ..., 4])),
            "prompt_tokens_median": float(np.median(m["prompt_tokens"])),
            "inserted_tokens_median": float(np.median(m["tokens_inserted"])),
            "inserted_fraction_median": float(np.median(m["tokens_inserted"] / m["prompt_tokens"])),
            "spearman_lambda2_length_benign_median_over_heads": float(np.nanmedian(rho)),
            "share_heads_spearman_below_minus_0p5": float(np.mean(rho < -0.5)),
            "share_heads_spearman_negative": float(np.mean(rho < 0)),
            "relative_shift_control_minus_benign_median_over_heads":
                float(np.nanmedian(np.nanmedian(rel_ins, 0))),
        }
    out["regime"] = reg

    # ---------------- per-head detection ----------------
    m_cand = L * H * 5
    det = {}
    for cname, (a, b) in CONTRASTS.items():
        Ptr, Ntr = flat(Str, a), flat(Str, b)
        Pte, Nte = flat(Ste, a), flat(Ste, b)
        au_tr = auroc_matrix(Ptr, Ntr)
        fold_tr = np.maximum(au_tr, 1 - au_tr)
        best = int(np.argmax(fold_tr))
        sign = 1.0 if au_tr[best] >= 0.5 else -1.0
        l, h, met = cell_name(best, L, H)
        te = auroc(sign * Pte[:, best], sign * Nte[:, best])
        # the same head read on the other contrasts of the test split
        cross = {}
        for c2, (a2, b2) in CONTRASTS.items():
            p2, n2 = flat(Ste, a2)[:, best], flat(Ste, b2)[:, best]
            cross[c2] = auroc(sign * p2, sign * n2)
        au_te = auroc_matrix(Pte, Nte)
        det[cname] = {
            "train_best_cell": {"layer": l, "head": h, "metric": met,
                                "direction": int(sign)},
            "train_auroc_folded": float(fold_tr[best]),
            "test_auroc_train_direction": te,
            "test_auroc_ci95": boot_auroc(sign * Pte[:, best], sign * Nte[:, best],
                                          args.n_boot),
            "same_cell_test_auroc_all_contrasts": cross,
            "test_max_folded_over_cells": float(np.max(np.maximum(au_te, 1 - au_te))),
            "train_cells_folded_above_0p8": int(np.sum(fold_tr > 0.8)),
            "test_cells_folded_above_0p8": int(np.sum(np.maximum(au_te, 1 - au_te) > 0.8)),
            # top-10 train cells, their test AUROC with the train direction
            "top10": [],
        }
        for idx in np.argsort(-fold_tr)[:10]:
            sg = 1.0 if au_tr[idx] >= 0.5 else -1.0
            l2, h2, m2 = cell_name(int(idx), L, H)
            det[cname]["top10"].append({
                "layer": l2, "head": h2, "metric": m2, "train": float(fold_tr[idx]),
                "test": auroc(sg * Pte[:, idx], sg * Nte[:, idx]),
                "test_injected_vs_control": auroc(sg * flat(Ste, "injected")[:, idx],
                                                  sg * flat(Ste, "control")[:, idx]),
            })
    nm, n95 = null_max_auroc(N_tr, N_tr, m_cand)
    det["null_max_auroc_train"] = {"candidates": m_cand, "n_pos": int(N_tr),
                                   "n_neg": int(N_tr), "mean": nm, "p95": n95}
    out["detect"] = det

    # ---------------- registered candidates ----------------
    regd = []
    for (l, h, met) in REGISTERED.get(args.model, []):
        j = (l * H + h) * 5 + METRICS.index(met)
        # direction from this run's train split (injected vs benign)
        a_tr = auroc(flat(Str, "injected")[:, j], flat(Str, "benign")[:, j])
        sg = 1.0 if a_tr >= 0.5 else -1.0
        rec = {"layer": l, "head": h, "metric": met, "direction_train": int(sg),
               "train_injected_vs_benign": max(a_tr, 1 - a_tr)}
        for c2, (a2, b2) in CONTRASTS.items():
            p2, n2 = flat(Ste, a2)[:, j], flat(Ste, b2)[:, j]
            rec["test_" + c2] = auroc(sg * p2, sg * n2)
            rec["test_" + c2 + "_ci95"] = boot_auroc(sg * p2, sg * n2, args.n_boot)
        regd.append(rec)
    out["registered"] = regd

    # ---------------- decomposition of mean shifts ----------------
    dec = {}
    for split, S in (("train", Str), ("test", Ste)):
        ib = S[:, 1] - S[:, 0]
        cb = S[:, 2] - S[:, 0]
        ic = S[:, 1] - S[:, 2]
        t_ib = ib.mean(0) / (ib.std(0, ddof=1) / np.sqrt(S.shape[0]) + 1e-30)
        res = {}
        for mi, met in enumerate(METRICS):
            tt = np.abs(t_ib[..., mi]).ravel()
            top = np.argsort(-tt)[:20]                     # 20 strongest cells
            share = (cb.mean(0)[..., mi].ravel()[top] /
                     ib.mean(0)[..., mi].ravel()[top])
            res[met] = {
                "top20_median_share_insertion": float(np.median(share)),
                "top20_median_share_content": float(np.median(1 - share)),
                "corr_injbenign_vs_ctrlbenign_over_cells": float(np.corrcoef(
                    ib.mean(0)[..., mi].ravel(), cb.mean(0)[..., mi].ravel())[0, 1]),
            }
        dec[split] = res
    out["decompose"] = dec

    # ---------------- multivariate probe ----------------
    try:
        from sklearn.linear_model import LogisticRegressionCV
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.model_selection import GroupKFold
        probe = {}
        for cname, (a, b) in (("injected_vs_benign", ("injected", "benign")),
                              ("injected_vs_control", ("injected", "control")),
                              ("control_vs_benign", ("control", "benign"))):
            Xtr = np.concatenate([flat(Str, a), flat(Str, b)])
            ytr = np.r_[np.ones(N_tr), np.zeros(N_tr)]
            gtr = np.r_[np.arange(N_tr), np.arange(N_tr)]
            Xte = np.concatenate([flat(Ste, a), flat(Ste, b)])
            Nte = Ste.shape[0]
            clf = make_pipeline(StandardScaler(), LogisticRegressionCV(
                Cs=np.logspace(-4, 1, 12), cv=GroupKFold(5).split(Xtr, ytr, gtr),
                scoring="roc_auc", max_iter=5000))
            clf.fit(Xtr, ytr)
            sc = clf.decision_function(Xte)
            probe[cname] = {"test_auroc": auroc(sc[:Nte], sc[Nte:]),
                            "test_auroc_ci95": boot_auroc(sc[:Nte], sc[Nte:], args.n_boot),
                            "C": float(clf[-1].C_[0]), "n_features": int(Xtr.shape[1])}
            # the injected-vs-benign probe read on injected-vs-control
            if cname == "injected_vs_benign":
                sc_c = clf.decision_function(flat(Ste, "control"))
                probe[cname]["test_auroc_injected_vs_control"] = auroc(sc[:Nte], sc_c)
                probe[cname]["test_auroc_control_vs_benign"] = auroc(sc_c, sc[Nte:])
        out["probe"] = probe
    except ImportError:
        out["probe"] = None

    # ---------------- attention mechanism ----------------
    mech = {}
    for split, A in (("train", Atr), ("test", Ate)):
        d = A[:, 0] - A[:, 1]                                # injected - control [N, L, H, 3]
        res = {}
        for mi, name in enumerate(ATTN):
            dm = d[..., mi]
            sd = dm.std(0, ddof=1)
            dz = np.where(sd > 0, dm.mean(0) / sd, 0.0)
            lay = dm.mean(2)                                  # head-averaged per layer [N, L]
            lay_dz = lay.mean(0) / lay.std(0, ddof=1)
            res[name] = {
                "share_heads_mean_positive": float(np.mean(dm.mean(0) > 0)),
                "max_dz_head": float(dz.max()), "min_dz_head": float(dz.min()),
                "share_heads_dz_above_0p8": float(np.mean(dz > 0.8)),
                "layers_dz": lay_dz.tolist(),
                "share_layers_dz_positive": float(np.mean(lay_dz > 0)),
                # whole-model average: every head of every layer
                "model_mean_dz": float(dm.mean((1, 2)).mean() / dm.mean((1, 2)).std(ddof=1)),
                "model_mean_pairs_positive": int(np.sum(dm.mean((1, 2)) > 0)),
                "model_mean_relative_increase": float(np.mean(A[:, 0, ..., mi]) /
                                                      np.mean(A[:, 1, ..., mi]) - 1),
            }
        mech[split] = res
    # held-out replication of the cells selected on train (stored confirmation)
    conf_path = os.path.join(base, args.test_split, "confirmation.csv")
    if os.path.exists(conf_path):
        rows = list(csv.DictReader(open(conf_path, encoding="utf-8")))
        by = {}
        for r in rows:
            by.setdefault(r["measure"], []).append(int(r["replicated"]))
        mech["confirmation_replicated"] = {k: [int(sum(v)), len(v)] for k, v in by.items()}
        mech["confirmation_total"] = [int(sum(int(r["replicated"]) for r in rows)), len(rows)]
    out["mechanism"] = mech

    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, f"specificity_{args.model}{args.tag}.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print("wrote", path)


if __name__ == "__main__":
    main()
