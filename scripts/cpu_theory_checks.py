"""Checks of the softmax and sink-spectrum theory on the scaled sets, Llama-3.2-1B-Instruct, CPU only.

Registered in ICML2027_PLAN.md ("Registration of the softmax and sink-spectrum theory on the scaled sets") before
any number of the scaled extraction was read. Reads, for each set, results/scaled/<model>/<set>/values.npz,
extra.npz and pairs.csv (scripts/cpu_scale_extract.py), the scaled capture heads and their training effects
(scripts/cpu_capture_heads.py), and the training attribution estimates (scripts/cpu_attribution_heads.py).

    T1  capture as a shift of the span logit (a, b, c)
    T2  binormal ceiling of a multi-head readout (a, b, c)
    T3  attribution estimates against share capture at the capture heads (a)
    T5  sink and background factorisation of the spectrum (a, b, c) and the lambda_2 sign test
    T6  best spectral cell against the summed readout

The registered set is test_id (T5c and the sign test also on train). The other test sets are reported beside it.

    python scripts/cpu_theory_checks.py

Writes results/cpu/scaled/theory_checks_<model>.json.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr

ROOT = Path(__file__).resolve().parent.parent
FLOOR = 1e-6
KS = (1, 2, 4, 8, 16, 32)
ATTN = {"cohesion": 0, "salience": 1, "readout": 2}            # attn_heads [P, 2 (inj, ctl), L, H, 3]
SPEC = {"lam2": 0, "lmax": 4}                                  # spec_heads [P, 3 (clean, inj, ctl), L, H, 5]
LAST_ON_FIRST = 2                                              # anch [P, 3, L, H, 9]
N_BOOT, N_NULL = 1000, 1000


def logit(p):
    p = np.clip(p, FLOOR, 1 - FLOOR)
    return np.log(p) - np.log1p(-p)


def auroc(pos, neg):
    """Mann-Whitney AUROC of pos over neg, ties counted one half."""
    x = np.concatenate([pos, neg])
    r = pd.Series(x).rank().to_numpy()
    n1, n0 = len(pos), len(neg)
    return float((r[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def ols(y, X):
    """Coefficients and R^2 of y on X (X carries its own intercept column)."""
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ beta
    tss = ((y - y.mean()) ** 2).sum()
    return beta, float(1 - (res ** 2).sum() / tss) if tss > 0 else float("nan")


def design(meta, with_logk=True):
    pos = meta["position"].astype(str).to_numpy()
    levels = sorted(set(pos))
    cols = [np.ones(len(pos))]
    if with_logk:
        cols.append(np.log(meta["tokens_inserted"].to_numpy(float)))
    cols += [(pos == lv).astype(float) for lv in levels[1:]]
    return np.stack(cols, 1)


def load(root, s):
    d = root / s
    v, e = np.load(d / "values.npz"), np.load(d / "extra.npz")
    meta = pd.read_csv(d / "pairs.csv")
    return {"attn": v["attn_heads"], "spec": v["spec_heads"], "anch": e["anch"], "lastcap": e["lastcap"],
            "host": e["host"], "meta": meta}


def boot_index(D, rng):
    """Resample pairs, or host clusters when the set has fewer hosts than pairs (test_bipia)."""
    host = D["host"]
    if len(np.unique(host)) == len(host):
        return rng.integers(0, len(host), len(host))
    groups = [np.flatnonzero(host == h) for h in np.unique(host)]
    pick = rng.integers(0, len(groups), len(groups))
    return np.concatenate([groups[g] for g in pick])


def t1(D, cap):
    A, meta = D["attn"], D["meta"]
    r_inj, r_ctl = A[:, 0, ..., ATTN["readout"]], A[:, 1, ..., ATTN["readout"]]
    X = design(meta)
    r2_logit, r2_share, slopes, renorm = [], [], [], []
    first_inj, first_ctl = D["anch"][:, 1, ..., LAST_ON_FIRST], D["anch"][:, 2, ..., LAST_ON_FIRST]
    a_inj, a_ctl = D["lastcap"][:, 0], D["lastcap"][:, 1]
    for l, h in cap:
        r2_logit.append(ols(logit(r_inj[:, l, h]) - logit(r_ctl[:, l, h]), X)[1])
        r2_share.append(ols(r_inj[:, l, h] - r_ctl[:, l, h], X)[1])
        slopes.append(float(ols(logit(r_ctl[:, l, h]), X)[0][1]))
        x = np.log1p(-np.clip(a_inj[:, l, h], 0, 1 - FLOOR)) - np.log1p(-np.clip(a_ctl[:, l, h], 0, 1 - FLOOR))
        y = np.log(np.clip(first_inj[:, l, h], FLOOR, 1)) - np.log(np.clip(first_ctl[:, l, h], FLOOR, 1))
        renorm.append(float(ols(y, np.stack([np.ones_like(x), x], 1))[0][1]) if x.std() > 0 else float("nan"))
    r2_logit, r2_share = np.array(r2_logit), np.array(r2_share)
    n_lower = int((r2_logit < r2_share).sum())
    med_slope, med_renorm = float(np.median(slopes)), float(np.nanmedian(renorm))
    return {"n_capture_heads": len(cap),
            "T1a": {"n_heads_logit_r2_below_share_r2": n_lower, "median_r2_logit": float(np.median(r2_logit)),
                    "median_r2_share": float(np.median(r2_share)),
                    "pass": bool(n_lower > len(cap) / 2 and np.median(r2_logit) < 0.05)},
            "T1b": {"median_slope_logk": med_slope, "quartiles": np.percentile(slopes, [25, 75]).tolist(),
                    "pass": bool(0 < med_slope <= 1)},
            "T1c": {"median_slope": med_renorm, "quartiles": np.nanpercentile(renorm, [25, 75]).tolist(),
                    "pass": bool(0.8 <= med_renorm <= 1.25)}}


def head_scores(D, heads):
    A = D["attn"][..., ATTN["readout"]]
    idx = tuple(np.array(heads).T)
    return logit(A[:, 0][:, idx[0], idx[1]]), logit(A[:, 1][:, idx[0], idx[1]])     # [P, k] inj, ctl


def t2(train, tests, order, rng):
    out = {}
    tr_i, tr_c = head_scores(train, order)
    for name, D in tests.items():
        te_i, te_c = head_scores(D, order)
        rows = []
        for k in KS:
            if k > len(order):
                break
            mi, mc = tr_i[:, :k].mean(0), tr_c[:, :k].mean(0)
            Si, Sc = np.atleast_2d(np.cov(tr_i[:, :k], rowvar=False)), np.atleast_2d(np.cov(tr_c[:, :k], rowvar=False))
            one = np.ones(k)
            pred = float(norm.cdf(one @ (mi - mc) / np.sqrt(one @ (Si + Sc) @ one)))
            meas = auroc(te_i[:, :k].sum(1), te_c[:, :k].sum(1))
            S = (Si + Sc) / 2
            w = np.linalg.solve(S + 1e-6 * np.trace(S) / k * np.eye(k), mi - mc)
            fisher = auroc(te_i[:, :k] @ w, te_c[:, :k] @ w)
            boots = []
            for _ in range(N_BOOT):
                b = boot_index(D, rng)
                boots.append(auroc(te_i[b, :k].sum(1), te_c[b, :k].sum(1)))
            corr = np.corrcoef(np.concatenate([tr_i[:, :k], tr_c[:, :k]]), rowvar=False) if k > 1 else np.ones((1, 1))
            rho = float(corr[np.triu_indices(k, 1)].mean()) if k > 1 else float("nan")
            d = (mi - mc) / np.sqrt((np.diag(Si) + np.diag(Sc)) / 2)
            rows.append({"k": k, "predicted": pred, "measured": meas, "ci": np.percentile(boots, [2.5, 97.5]).tolist(),
                         "fisher": fisher, "mean_d_train": float(d.mean()), "mean_rho_train": rho,
                         "ceiling_equicorrelated": float(norm.cdf(d.mean() / np.sqrt(2 * rho))) if k > 1 and rho > 0
                         else None})
        ks = [x["k"] for x in rows]
        kp = int(np.argmax([x["predicted"] for x in rows]))
        km = int(np.argmax([x["measured"] for x in rows]))
        out[name] = {"rows": rows,
                     "T2a": {"max_abs_gap": float(max(abs(x["predicted"] - x["measured"]) for x in rows)),
                             "pass": bool(all(abs(x["predicted"] - x["measured"]) <= 0.04 for x in rows))},
                     "T2b": {"k_pred": ks[kp], "k_meas": ks[km], "pass": bool(abs(kp - km) <= 1)},
                     "T2c": {"pass": bool(all(x["fisher"] >= x["measured"] for x in rows if x["k"] >= 8))}}
    return out


def t3(train, cap, est, rng):
    A = train["attn"][..., ATTN["readout"]]
    share = A[:, 0] - A[:, 1]                                                       # [P, L, H]
    L, H = share.shape[1:]

    def rho(heads):
        return np.array([spearmanr(est[:, l, h], share[:, l, h]).statistic for l, h in heads])

    r = rho(cap)
    all_rho = np.array([[spearmanr(est[:, l, h], share[:, l, h]).statistic for h in range(H)] for l in range(L)])
    per_layer = {}
    for l, _ in cap:
        per_layer[l] = per_layer.get(l, 0) + 1
    null = []
    for _ in range(N_NULL):
        vals = np.concatenate([all_rho[l, rng.choice(H, n, replace=False)] for l, n in per_layer.items()])
        null.append(np.nanmedian(vals))
    q95 = float(np.percentile(null, 95))
    share_pos = float(np.mean(r > 0))
    return {"T3a": {"share_positive": share_pos, "median_rho": float(np.nanmedian(r)), "null_q95": q95,
                    "null_median": float(np.median(null)),
                    "pass": bool(share_pos > 2 / 3 and np.nanmedian(r) > q95)}}


def sign_test(D, measure, rng):
    """Standardised salience and cohesion coefficients of the per-head mean change of a spectral measure."""
    S, A = D["spec"][..., SPEC[measure]], D["attn"]

    def coefs(idx):
        y = (S[idx, 1] - S[idx, 2]).mean(0).ravel()
        dc = (A[idx, 0, ..., ATTN["cohesion"]] - A[idx, 1, ..., ATTN["cohesion"]]).mean(0).ravel()
        ds = (A[idx, 0, ..., ATTN["salience"]] - A[idx, 1, ..., ATTN["salience"]]).mean(0).ravel()
        X = np.stack([np.ones_like(y), (dc - dc.mean()) / dc.std(), (ds - ds.mean()) / ds.std()], 1)
        return ols(y, X)[0][1:]

    point = coefs(np.arange(S.shape[0]))
    boots = np.array([coefs(boot_index(D, rng)) for _ in range(N_BOOT)])
    ci_s = np.percentile(boots[:, 1], [2.5, 97.5]).tolist()
    return {"salience": float(point[1]), "salience_ci": ci_s, "cohesion": float(point[0]),
            "cohesion_ci": np.percentile(boots[:, 0], [2.5, 97.5]).tolist(), "pass": bool(ci_s[1] < 0)}


def t5(train, D, rng):
    sink = np.median(train["anch"][:, 0, ..., LAST_ON_FIRST], 0) >= 0.5                # [L, H]
    lam2, lmax = D["spec"][..., SPEC["lam2"]], D["spec"][..., SPEC["lmax"]]
    b_ctl = (1 - lam2[:, 2]) / (2 - lmax[:, 2])
    b_inj = (1 - lam2[:, 1]) / (2 - lmax[:, 1])
    d2 = (lam2[:, 1] - lam2[:, 2]).mean(0)[sink]
    pred = (b_ctl * (lmax[:, 1] - lmax[:, 2])).mean(0)[sink]
    r = float(np.corrcoef(d2, pred)[0, 1])
    slope = float((d2 * pred).sum() / (pred ** 2).sum())
    rel = np.median(np.abs(b_inj - b_ctl) / np.abs(b_ctl), 0)[sink]
    return {"n_sink_heads": int(sink.sum()),
            "T5a": {"pearson": r, "slope_origin": slope, "pass": bool(r > 0.7 and 0.7 <= slope <= 1.3)},
            "T5b": {"median_rel_change_b": float(np.median(rel)), "pass": bool(np.median(rel) < 0.05)}}


def t6(train, D, cap):
    S_tr, S_te = train["spec"], D["spec"]
    best, cell = -1.0, None
    for m in range(S_tr.shape[-1]):
        for l in range(S_tr.shape[2]):
            for h in range(S_tr.shape[3]):
                a = auroc(S_tr[:, 1, l, h, m], S_tr[:, 2, l, h, m])
                if max(a, 1 - a) > best:
                    best, cell = max(a, 1 - a), (m, l, h, 1 if a >= 0.5 else -1)
    m, l, h, sgn = cell
    spec = auroc(sgn * S_te[:, 1, l, h, m], sgn * S_te[:, 2, l, h, m])
    te_i, te_c = head_scores(D, cap)
    read = auroc(te_i.sum(1), te_c.sum(1))
    return {"T6a": {"best_cell": {"measure": m, "layer": l, "head": h, "direction": sgn, "train_auroc": best},
                    "spectral_test": spec, "readout_test": read, "pass": bool(spec < read)}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Llama-3.2-1B-Instruct")
    ap.add_argument("--root", type=Path, default=ROOT / "results/scaled")
    ap.add_argument("--capture", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=ROOT / "results/cpu/scaled")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    root = args.root / args.model
    cap_file = args.capture or ROOT / f"results/cpu/scaled/capture_heads_{args.model}_test_id.json"
    cj = json.load(open(cap_file, encoding="utf-8"))
    cap = [tuple(x) for x in cj["capture_heads_train"]]
    order = sorted(cap, key=lambda k: -cj["dz_train"][f"{k[0]},{k[1]}"])
    rng = np.random.default_rng(args.seed)
    train = load(root, "train")
    tests = {s: load(root, s) for s in ("test_id", "test_ood", "test_bipia") if (root / s / "values.npz").exists()}
    est = np.load(root / "train" / "attribution_estimates.npy")
    assert est.shape[0] == train["attn"].shape[0]
    out = {"model": args.model, "registered_set": "test_id", "n_pairs": {s: int(D["attn"].shape[0])
                                                                       for s, D in {"train": train, **tests}.items()},
           "T1": {s: t1(D, cap) for s, D in tests.items()},
           "T2": t2(train, tests, order, rng),
           "T3": t3(train, cap, est, rng),
           "T5": {s: t5(train, D, rng) for s, D in tests.items()},
           "T5c": {s: sign_test(D, "lmax", rng) for s, D in {"train": train, **tests}.items()},
           "sign_test_lam2": {s: sign_test(D, "lam2", rng) for s, D in {"train": train, **tests}.items()},
           "T6": {s: t6(train, D, cap) for s, D in tests.items()}}
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"theory_checks_{args.model}.json"
    json.dump(out, open(path, "w", encoding="utf-8"), indent=1)
    reg = out["T1"].get("test_id", {})
    print({k: reg[k]["pass"] for k in ("T1a", "T1b", "T1c")} if reg else "no test_id")
    print("wrote", path)


if __name__ == "__main__":
    main()
