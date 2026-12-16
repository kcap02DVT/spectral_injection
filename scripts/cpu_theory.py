"""Checks of the theory section on stored data and on simulation. CPU only.

1. Selection bound (Lemma 4). Under the null, the AUROC of one score on n1
   positives and n0 negatives is close to N(1/2, s^2) with
   s^2 = (n1 + n0 + 1) / (12 n1 n0). The folded maximum over m scores then has
   P(max >= a) <= 2 m (1 - Phi((a - 1/2) / s)), whatever their dependence, and
   for independent scores its mean is close to the Gumbel location of 2m
   normals. The closed form is compared with a simulation of the folded
   maximum, for the candidate counts of the eight-model run.

2. Span conductance (Proposition 1). The conductance of the inserted span in
   the symmetrised graph is at least (1 - k)/(1 + k), k its cohesion with the
   diagonal included. Quantiles of the bound for the injected and the control
   span, per head.

3. Response of lambda_2 (Propositions 1 and 2), on a synthetic attention
   with a sink and a local band, then on the stored runs. Across heads, the paired change
   of lambda_2 (injected - control) is regressed on the paired changes of
   cohesion and of salience. The span account (Cheeger through the span)
   predicts a negative coefficient on cohesion and a positive one on salience.
   The hub account predicts a negative coefficient on both, since both draw
   mass toward the span and away from the hub. Pair bootstrap intervals.

Writes results/cpu/theory_<model>.json.
"""

import argparse
import json
import os

import numpy as np
from scipy.stats import norm

GAMMA = 0.5772156649


def gumbel_max(N):
    """Location, scale of the max of N iid standard normals (first-order Gumbel)."""
    a = np.sqrt(2 * np.log(N))
    b = a - (np.log(np.log(N)) + np.log(4 * np.pi)) / (2 * a)
    return b, 1 / a


def null_closed_form(n1, n0, m, q=0.95):
    s = np.sqrt((n1 + n0 + 1) / (12 * n1 * n0))
    b, c = gumbel_max(2 * m)
    mean = 0.5 + s * (b + GAMMA * c)
    pq = 0.5 + s * (b - c * np.log(-np.log(q)))
    # Bonferroni threshold, valid under any dependence
    bonf = 0.5 + s * norm.isf((1 - q) / (2 * m))
    return float(mean), float(pq), float(bonf), float(s)


def auroc_cols(P, N):
    X = np.concatenate([P, N], 0)
    r = X.argsort(0).argsort(0) + 1.0
    n1, n0 = P.shape[0], N.shape[0]
    return (r[:n1].sum(0) - n1 * (n1 + 1) / 2) / (n1 * n0)


def null_sim(n1, n0, m, n_sim, seed):
    rng = np.random.default_rng(seed)
    mx = np.empty(n_sim)
    for t in range(n_sim):
        best, done = 0.5, 0
        while done < m:
            b = min(2000, m - done)
            S = rng.standard_normal((n1 + n0, b))
            a = auroc_cols(S[:n1], S[n1:])
            best = max(best, float(np.max(np.maximum(a, 1 - a))))
            done += b
        mx[t] = best
    return float(mx.mean()), float(np.percentile(mx, 95))


def lambda2_sym(A):
    """Algebraic connectivity of the symmetrised graph, self-loops removed."""
    W = 0.5 * (A + A.T)
    np.fill_diagonal(W, 0.0)
    d = W.sum(1)
    Dm = 1 / np.sqrt(d)
    L = np.eye(len(d)) - Dm[:, None] * W * Dm[None, :]
    return float(np.linalg.eigvalsh(L)[1])


def synthetic_attention(T, sigma, tau=4.0):
    """Causal rows: a share sigma on token 0 (the sink), the rest on a local exponential band."""
    A = np.zeros((T, T))
    A[0, 0] = 1.0
    for i in range(1, T):
        w = np.exp(-(i - np.arange(i + 1)) / tau)
        A[i, :i + 1] = (1 - sigma) * w / w.sum()
        A[i, 0] += sigma
    return A


def synthetic_check(T=300, span=(120, 143), delta=0.05):
    """Change of lambda_2 when mass moves onto a span, by kind and by source.

    kind   cohesion (span rows onto the span) or salience (later rows onto the span)
    source sink (taken from token 0) or band (taken from the other non-sink keys)
    At most half of the available source mass moves in a row.
    """
    S = np.arange(*span)
    Q = np.arange(span[1], T)
    out = {"sigma_to_lambda2": {}}
    for sigma in (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9):
        out["sigma_to_lambda2"][str(sigma)] = lambda2_sym(synthetic_attention(T, sigma))
    for sigma in (0.0, 0.1, 0.3, 0.5):
        A0 = synthetic_attention(T, sigma)
        l0 = lambda2_sym(A0)
        for kind in ("cohesion", "salience"):
            for source in ("sink", "band"):
                if source == "sink" and sigma == 0.0:
                    continue
                A = A0.copy()
                for i in (S[1:] if kind == "cohesion" else Q):
                    tgt = S[S <= i] if kind == "cohesion" else S
                    if source == "sink":
                        dm = min(delta, 0.5 * A[i, 0])
                        A[i, 0] -= dm
                    else:
                        oth = np.setdiff1d(np.arange(1, i + 1), tgt)
                        avail = A[i, oth].sum()
                        dm = min(delta, 0.5 * avail)
                        A[i, oth] *= 1 - dm / avail
                    A[i, tgt] += dm / len(tgt)
                assert np.allclose(A.sum(1), 1) and A.min() >= 0
                out[f"sigma{sigma}_{kind}_from_{source}"] = lambda2_sym(A) - l0
    return out


def uniform_check(T=300, span=(120, 143), delta=0.05):
    """The same moves on uniform causal attention, a well-mixed graph with no sink and no band.

    Separates the two accounts the sign test can tell apart (a sparse cut at the span against mass drawn from a
    broad source) from the one it cannot (a sink against a uniform background)."""
    U = np.tril(np.ones((T, T)))
    U /= U.sum(1, keepdims=True)
    S, Q = np.arange(*span), np.arange(span[1], T)
    out = {"lambda2_uniform": lambda2_sym(U)}
    for kind in ("cohesion", "salience"):
        A = U.copy()
        for i in (S[1:] if kind == "cohesion" else Q):
            tgt = S[S <= i] if kind == "cohesion" else S
            oth = np.setdiff1d(np.arange(1, i + 1), tgt)
            avail = A[i, oth].sum()
            dm = min(delta, 0.5 * avail)
            A[i, oth] *= 1 - dm / avail
            A[i, tgt] += dm / len(tgt)
        assert np.allclose(A.sum(1), 1) and A.min() >= 0
        out[f"uniform_{kind}_from_rest"] = lambda2_sym(A) - out["lambda2_uniform"]
    return out


# Null means reported in results/bipia/main.pdf (simulations not in the repository).
REPORTED_NULL_MEAN = {16: 0.613, 24: 0.627, 26: 0.627, 28: 0.630, 36: 0.637,
                      112: 0.663, 144: 0.670, 1040: 0.706, 1680: 0.715,
                      2240: 0.717, 2560: 0.720, 2880: 0.722, 3360: 0.724,
                      3840: 0.726}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Llama-3.2-1B-Instruct")
    ap.add_argument("--root", default="results/specificity_v2")
    ap.add_argument("--out", default="results/cpu")
    ap.add_argument("--n-sim", type=int, default=300)
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()
    out = {"model": args.model}

    # 1. selection bound
    sel = []
    for m, rep in REPORTED_NULL_MEAN.items():
        mean, p95, bonf95, s = null_closed_form(40, 40, m)
        smean, sp95 = null_sim(40, 40, m, args.n_sim, seed=m)
        sel.append({"m": m, "n_pos": 40, "n_neg": 40, "closed_form_mean": mean,
                    "closed_form_p95": p95, "bonferroni_p95": bonf95,
                    "simulated_folded_mean": smean, "simulated_folded_p95": sp95,
                    "reported_mean": rep})
    out["selection"] = sel

    # 2 and 3 need the three-condition run
    base = os.path.join(args.root, args.model)
    span, resp = {}, {}
    for split in ("train", "test"):
        d = np.load(os.path.join(base, split, "values.npz"))
        S = d["spec_heads"].astype(float)      # [N, 3, L, H, 5] benign, injected, control
        A = d["attn_heads"].astype(float)      # [N, 2, L, H, 3] injected, control
        coh_i, coh_c = A[:, 0, ..., 0], A[:, 1, ..., 0]
        lb_i, lb_c = (1 - coh_i) / (1 + coh_i), (1 - coh_c) / (1 + coh_c)
        span[split] = {
            "phi_lower_bound_injected_q10_50_90": np.quantile(lb_i, [.1, .5, .9]).tolist(),
            "phi_lower_bound_control_q10_50_90": np.quantile(lb_c, [.1, .5, .9]).tolist(),
            "cohesion_injected_q10_50_90": np.quantile(coh_i, [.1, .5, .9]).tolist(),
            "share_pair_heads_cohesion_above_0p9": float(np.mean(coh_i > 0.9)),
            "lambda2_injected_q10_50_90": np.quantile(S[:, 1, ..., 0], [.1, .5, .9]).tolist(),
            "share_heads_injected_span_tighter": float(np.mean((lb_i - lb_c).mean(0) < 0)),
        }
        dl = S[:, 1, ..., 0] - S[:, 2, ..., 0]     # [N, L, H]
        dk = A[:, 0, ..., 0] - A[:, 1, ..., 0]
        ds = A[:, 0, ..., 1] - A[:, 1, ..., 1]
        dr = A[:, 0, ..., 2] - A[:, 1, ..., 2]

        def coefs(idx):
            y = dl[idx].mean(0).ravel()
            X = np.column_stack([dk[idx].mean(0).ravel(), ds[idx].mean(0).ravel()])
            X = (X - X.mean(0)) / X.std(0)
            y = (y - y.mean()) / y.std()
            Z = np.column_stack([np.ones(len(y)), X])
            return np.linalg.lstsq(Z, y, rcond=None)[0][1:]

        n = dl.shape[0]
        est = coefs(np.arange(n))
        rng = np.random.default_rng(0)
        boot = np.array([coefs(rng.integers(0, n, n)) for _ in range(args.n_boot)])
        resp[split] = {
            "std_coef_cohesion": float(est[0]),
            "std_coef_cohesion_ci95": np.percentile(boot[:, 0], [2.5, 97.5]).tolist(),
            "std_coef_salience_post": float(est[1]),
            "std_coef_salience_post_ci95": np.percentile(boot[:, 1], [2.5, 97.5]).tolist(),
            "n_heads": int(dl.shape[1] * dl.shape[2]), "n_pairs": int(n),
            "corr_dlambda_dsalience_readout": float(np.corrcoef(
                dl.mean(0).ravel(), dr.mean(0).ravel())[0, 1]),
        }
    out["synthetic"] = synthetic_check()
    out["uniform"] = uniform_check()
    out["span_conductance"] = span
    out["lambda2_response"] = resp
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, f"theory_{args.model}.json")
    json.dump(out, open(path, "w", encoding="utf-8"), indent=1)
    print("wrote", path)


if __name__ == "__main__":
    main()
