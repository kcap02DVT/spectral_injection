"""TA2 to TA5 of the readout account (ICML2027_PLAN.md, fourth amendment of 23 December 2026), Llama-3.2-1B-Instruct
scaled email sets, CPU.

Every readout is fitted once on the training pairs with the gate's protocol (injected positive, clean and foreign text
negative, standardised L2 logistic regression, C in {0.01, 0.1, 1} by five-fold cross-validation grouped by mailbox,
scripts/cpu_anchored_readout.cv_scores and fit) and read once on each test set. Head arrays come from
results/scaled/<model>/heads_pod/heads_<set>.npz (ext, all: [P, L, H, D] per prompt; span: the inserted span's own
term, for injected and control prompts).

  values@external    ext                                  TELL
  whole_outputs@all  all
  resid@all          the residual stream after every layer at the last token (the gate's)
  rest               all - ext                            the head outputs' part read outside the external content
  tell+rest          [ext, all - ext]
  host_only          ext - span (ext for clean prompts)   TELL without the span's own term

TA2. tell+rest's AUROC of injected against foreign text is >= whole_outputs@all's and <= TELL's + 0.003 on each test
     set, and a logistic stack of TELL's and rest's out-of-fold training scores (at their selected C) changes TELL's
     AUROC by less than 0.003 on each test set.
TA3. host_only's AUROC by position, injected and foreign prompts of the pairs at that position, orders start > middle >
     end on every test set; TELL's is lowest at the middle on at least two of the three.
TA4. For TELL, whole_outputs@all and resid@all, the share of pairs whose injected score is above its own control's is
     >= 0.99 on test_id and test_bipia and >= 0.98 on test_ood; and on each set the three AUROCs are in the order of
     median(s_inj - s_ctl) / sd(s_ctl).
TA5. The item-level difference TELL minus resid@all (per injected prompt, the share of foreign-text prompts it
     outscores, ties one half) has a negative Spearman with tokens_inserted on each test set.

    python scripts/cpu_theory_ta.py [--threads 4]
-> results/cpu/scaled/theory_ta_<model>.json (scores of each fitted readout cached in theory_ta_cache_<model>/)
"""
import argparse
import gc
import json
import os
import sys
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(SCRIPTS / "baselines"))
POS = ("start", "middle", "end")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Llama-3.2-1B-Instruct")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    os.environ["OMP_NUM_THREADS"] = str(a.threads)
    from scipy.stats import spearmanr
    from sklearn.linear_model import LogisticRegression
    from cpu_anchored_readout import CS, auroc_rank, cv_scores, fit, labels
    from cpu_theory_readouts import item_auc
    from cpu_values_gate import splits
    S = splits(a.model)
    tests = [t for t in S if t != "train"]
    y = labels(S["train"].P)
    gtr = np.repeat(S["train"].groups, 3)
    pod = ROOT / "results/scaled" / a.model / "heads_pod"

    def heads(s, kind):
        """[P*3, L*H*D] float32 for kind in ext, all, rest, host."""
        with np.load(pod / f"heads_{s}.npz") as z:
            out = []
            for c in ("clean", "inj", "ctl"):
                e = z[f"ext_{c}"].astype(np.float32)
                if kind == "ext":
                    x = e
                elif kind == "all":
                    x = z[f"all_{c}"].astype(np.float32)
                elif kind == "rest":
                    x = z[f"all_{c}"].astype(np.float32) - e
                elif kind == "host":
                    x = e - z[f"span_{c}"].astype(np.float32) if c != "clean" else e
                out.append(x.reshape(len(x), -1))
                del e
        X = np.stack(out, 1).reshape(S[s].P * 3, -1)
        assert np.isfinite(X).all(), (s, kind)
        return X

    def resid(s):
        return S[s].hid[:, :, 1:].astype(np.float32).reshape(S[s].P * 3, -1)

    scores, oof, sel = {}, {}, {}

    cache = ROOT / "results/cpu/scaled" / f"theory_ta_cache_{a.model}"
    cache.mkdir(parents=True, exist_ok=True)

    def trained(name, X_of):
        f = cache / f"{name.replace('@', '_').replace('+', '_')}.npz"
        if f.exists():
            with np.load(f, allow_pickle=False) as z:
                scores[name] = {t: z[t] for t in tests}
                oof[name] = z["oof"]
                sel[name] = json.loads(str(z["sel"]))
            print(name, "cached", sel[name], flush=True)
            return
        Xtr = X_of("train")
        best = None
        for C in CS:
            sc = cv_scores(Xtr, y, gtr, C)
            au = auroc_rank(sc[y == 1], sc[y == 0])
            if best is None or au > best[0] + 1e-12:
                best = (au, C, sc)
        m = fit(Xtr, y, best[1])
        nf = Xtr.shape[1]
        del Xtr
        gc.collect()
        scores[name] = {}
        for t in tests:
            Xt = X_of(t)
            scores[name][t] = m.decision_function(Xt).reshape(-1, 3)
            del Xt
        oof[name] = best[2]
        sel[name] = {"C": best[1], "cv_auroc": best[0], "features": int(nf)}
        del m
        gc.collect()
        np.savez(f, oof=oof[name], sel=json.dumps(sel[name]), **scores[name])
        print(name, sel[name], {t: round(auroc_rank(scores[name][t][:, 1], scores[name][t][:, 2]), 4) for t in tests},
              flush=True)

    trained("values@external", lambda s: heads(s, "ext"))
    trained("whole_outputs@all", lambda s: heads(s, "all"))
    trained("resid@all", resid)
    trained("rest", lambda s: heads(s, "rest"))
    trained("host_only", lambda s: heads(s, "host"))
    trained("tell+rest", lambda s: np.concatenate([heads(s, "ext"), heads(s, "rest")], 1))

    I_F = {n: {t: auroc_rank(sc[t][:, 1], sc[t][:, 2]) for t in tests} for n, sc in scores.items()}
    gate = json.load(open(ROOT / f"results/cpu/scaled/gate_g1_{a.model}.json", encoding="utf-8"))["detectors"]
    res = {"model": a.model, "selection": sel, "auroc_I_vs_F": I_F,
           "protocol_check_vs_gate": {n: {t: I_F[n][t] - gate[n][t]["I_vs_F"] for t in tests}
                                      for n in ("values@external", "whole_outputs@all", "resid@all") if n in gate}}

    # TA2
    st = LogisticRegression(max_iter=5000).fit(np.c_[oof["values@external"], oof["rest"]], y)
    stack = {t: auroc_rank(*(st.decision_function(np.c_[scores["values@external"][t][:, j], scores["rest"][t][:, j]])
                             for j in (1, 2))) for t in tests}
    tell = I_F["values@external"]
    ta2 = {t: {"tell+rest": I_F["tell+rest"][t], "whole": I_F["whole_outputs@all"][t], "tell": tell[t],
               "stack": stack[t], "stack_minus_tell": stack[t] - tell[t],
               "between": bool(I_F["whole_outputs@all"][t] <= I_F["tell+rest"][t] <= tell[t] + 0.003),
               "stack_ok": bool(abs(stack[t] - tell[t]) < 0.003)} for t in tests}
    res["TA2"] = {"per_set": ta2, "stack_coef": st.coef_.ravel().tolist(),
                  "holds": bool(all(v["between"] and v["stack_ok"] for v in ta2.values()))}

    # TA3
    ta3 = {}
    for t in tests:
        pos = np.array([r["position"] for r in S[t].rows])
        by = {n: {p: auroc_rank(scores[n][t][pos == p, 1], scores[n][t][pos == p, 2]) for p in POS}
              for n in ("host_only", "values@external")}
        by["n"] = {p: int((pos == p).sum()) for p in POS}
        h, v = by["host_only"], by["values@external"]
        by["host_order_ok"] = bool(h["start"] > h["middle"] > h["end"])
        by["tell_lowest_middle"] = bool(v["middle"] < min(v["start"], v["end"]))
        ta3[t] = by
    res["TA3"] = {"per_set": ta3, "holds": bool(all(ta3[t]["host_order_ok"] for t in tests)
                                                and sum(ta3[t]["tell_lowest_middle"] for t in tests) >= 2)}

    # TA4
    ta4, ok = {}, True
    for t in tests:
        d = {}
        for n in ("values@external", "whole_outputs@all", "resid@all"):
            x = scores[n][t]
            m = x[:, 1] - x[:, 2]
            d[n] = {"paired_win": float((m > 0).mean() + 0.5 * (m == 0).mean()),
                    "margin_over_spread": float(np.median(m) / x[:, 2].std()), "auroc": I_F[n][t]}
        floor = 0.98 if t == "test_ood" else 0.99
        wins = all(v["paired_win"] >= floor for v in d.values())
        order_auc = sorted(d, key=lambda n: d[n]["auroc"])
        order_ms = sorted(d, key=lambda n: d[n]["margin_over_spread"])
        d["wins_ok"], d["order_ok"] = bool(wins), bool(order_auc == order_ms)
        ok &= wins and order_auc == order_ms
        ta4[t] = d
    res["TA4"] = {"per_set": ta4, "holds": bool(ok)}

    # TA5
    ta5 = {}
    for t in tests:
        k = np.array([r["tokens_inserted"] for r in S[t].rows])
        g = item_auc(scores["values@external"][t][:, 1], scores["values@external"][t][:, 2]) - \
            item_auc(scores["resid@all"][t][:, 1], scores["resid@all"][t][:, 2])
        ta5[t] = {"spearman_gap_tokens": float(spearmanr(g, k).statistic), "mean_gap": float(g.mean())}
    res["TA5"] = {"per_set": ta5, "holds": bool(all(v["spearman_gap_tokens"] < 0 for v in ta5.values()))}

    out = ROOT / f"results/cpu/scaled/theory_ta_{a.model}.json"
    json.dump(res, open(out, "w", encoding="utf-8"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "selection"}, indent=1))


if __name__ == "__main__":
    main()
