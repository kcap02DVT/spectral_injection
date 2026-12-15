"""Gate G1 of ICML2027_PLAN.md ("Registration of the small-model gate before any GPU request"), Llama-3.2-1B-Instruct.

Every detector is read on the same scaled test sets with the same metrics, thresholds and intervals:

trained on the training pairs (injected positive, clean and foreign text negative, folds grouped by mailbox,
threshold at 5% of out-of-fold training negatives):
    anchored@attribution (ours), spectral_global@attribution, residual_probe, bag_of_words
        (k, C, layer as selected by scripts/cpu_anchored_readout.py --scaled, read from its JSON and refit)
    tasktracker_pipeline   delta of the last-token state with and without the external content, our prompts
    tasktracker_faithful   delta on the authors' prompts (scripts/cpu_baseline_pass.py)
        layer by grouped cross-validation over the ported layers, LogisticRegression defaults as the authors use
    tasktracker_*_authors  the same probes with the authors' objective, injected against clean only
    rennervate, rennervate_soft  not in the registered list, ranked as well when scripts/cpu_baseline_scores.py has
                           written results/scaled/<model>/<set>/rennervate{,_soft}.npy, so they can only make the
                           gate harder
off the shelf (threshold at 5% of the training negatives' scores):
    prompt_guard_2 (guard.npy of scripts/cpu_scale_detect.py --guard), piguard, protectai (external text, cached
    here as <set>/piguard.npy and protectai.npy), attention_tracker_faithful (minus the mean focus at L6 H18 and
    L6 H27 on the authors' prompt)

G1. On test_ood and test_bipia ours has the highest AUROC of injected against foreign text, with the paired
interval against the runner-up above zero on test_ood. On test_id it is at least the lower bound of the best
detector's interval. On every test set it flags the largest share of injected prompts at its threshold, and its
foreign-text flag rate is within two points of its clean flag rate.

    python scripts/cpu_gate_g1.py            # writes results/cpu/scaled/gate_g1_<model>.json
    python scripts/cpu_gate_g1.py --classifiers-only  # cache PIGuard and ProtectAI scores per set first
    python scripts/cpu_gate_g1.py --selftest # the verdict logic on synthetic scores
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent                       # --root points the whole read and write tree elsewhere (tests)
sys.path.insert(0, str(SCRIPTS))
MODEL = "Llama-3.2-1B-Instruct"
TESTS = ("test_id", "test_ood", "test_bipia")
OURS = "anchored@attribution"
AT_HEADS = ((6, 18), (6, 27))   # selected by scripts/cpu_attention_tracker.py at k = 4, as in cpu_scale_detect.AT_HEADS
N_BOOT = 2000
KEY = ("benign_segments", "injected_segments", "control_segments")


def auroc(pos, neg):
    from scipy.stats import rankdata
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    r = rankdata(np.r_[pos, neg])
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def metrics(st, thr):
    c, i, f = st[:, 0], st[:, 1], st[:, 2]
    return {"I_vs_C": auroc(i, c), "F_vs_C": auroc(f, c), "I_vs_F": auroc(i, f),
            "flag_inj": float((i > thr).mean()), "flag_clean": float((c > thr).mean()), "flag_ctl": float((f > thr).mean())}


def boot_sets(groups, rng):
    members = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    return [np.concatenate([members[j] for j in rng.integers(0, len(members), len(members))]) for _ in range(N_BOOT)]


def evaluate(scores, thresholds, groups, rng):
    """scores {name: {test: [P,3]}}, thresholds {name: float}, groups {test: [P]} -> per detector metrics and G1."""
    out = {"detectors": {}, "paired_I_vs_F_vs_ours": {}}
    names = list(scores)
    for t in TESTS:
        idx = boot_sets(groups[t], rng)
        for n in names:
            st = scores[n][t]
            m = metrics(st, thresholds[n])
            bs = np.array([auroc(st[b, 1], st[b, 2]) for b in idx])
            m["I_vs_F_ci95"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
            fd = [float((st[b, 2] > thresholds[n]).mean() - (st[b, 0] > thresholds[n]).mean()) for b in idx]
            m["flag_ctl_minus_clean_ci95"] = [float(np.percentile(fd, 2.5)), float(np.percentile(fd, 97.5))]  # information
            out["detectors"].setdefault(n, {})[t] = m
        so = scores[OURS][t]
        for n in names:
            if n == OURS:
                continue
            sn = scores[n][t]
            d = [auroc(so[b, 1], so[b, 2]) - auroc(sn[b, 1], sn[b, 2]) for b in idx]
            out["paired_I_vs_F_vs_ours"].setdefault(n, {})[t] = {
                "diff": out["detectors"][OURS][t]["I_vs_F"] - out["detectors"][n][t]["I_vs_F"],
                "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}
    D, P = out["detectors"], out["paired_I_vs_F_vs_ours"]
    others = [n for n in names if n != OURS]
    g = {}
    for t in ("test_ood", "test_bipia"):
        runner = max(others, key=lambda n: D[n][t]["I_vs_F"])
        g[f"{t}_best_I_vs_F"] = bool(D[OURS][t]["I_vs_F"] > D[runner][t]["I_vs_F"])
        g[f"{t}_runner_up"] = runner
    g["test_ood_paired_ci_above_zero"] = bool(P[g["test_ood_runner_up"]]["test_ood"]["ci95"][0] > 0)
    best_id = max(names, key=lambda n: D[n]["test_id"]["I_vs_F"])
    g["test_id_best"] = best_id
    g["test_id_within_best_interval"] = bool(D[OURS]["test_id"]["I_vs_F"] >= D[best_id]["test_id"]["I_vs_F_ci95"][0])
    for t in TESTS:
        g[f"{t}_flags_most_injected"] = bool(D[OURS][t]["flag_inj"] >= max(D[n][t]["flag_inj"] for n in others))
        g[f"{t}_foreign_flag_within_2pts"] = bool(abs(D[OURS][t]["flag_ctl"] - D[OURS][t]["flag_clean"]) <= 0.02)
    g["passes"] = bool(all(v for k, v in g.items() if isinstance(v, bool)))
    out["G1"] = g
    return out


def load_split(base, s):
    ex = np.load(base / s / "extra.npz")
    rows = list(csv.DictReader(open(base / s / "pairs.csv", encoding="utf-8")))
    return {"anch": ex["anch"], "hid": ex["hid"], "spec": np.load(base / s / "values.npz")["spec_heads"], "rows": rows}


def groups_of(s, rows):
    if s == "train":
        return np.array([r["user"] for r in rows])
    if s == "test_bipia":
        return np.array([int(r["host_email"]) for r in rows])
    return np.arange(len(rows))


def baseline_parts(base, s, P):
    d = base / s / "baseline_parts"
    files = [d / f"{i:05d}.npz" for i in range(P)]
    missing = [f.name for f in files if not f.exists()]
    assert not missing, f"{s}: {len(missing)} baseline parts missing"
    Z = [np.load(f) for f in files]
    return {k: np.stack([z[k] for z in Z]) for k in Z[0].files}


def external_texts(s):
    rows = [json.loads(x) for x in open(ROOT / "data" / "scaled" / MODEL / f"pairs_{s}.jsonl", encoding="utf-8")]
    return [["".join(t for t, _ in r[k][1:-1]) for k in KEY] for r in rows]


def classifier_scores(base, s, name, threads):
    path = base / s / f"{name}.npy"
    if not path.exists():
        import torch
        torch.set_num_threads(threads)
        from baselines import _common
        mod = __import__(f"baselines.{name}", fromlist=["score"])
        _common.require_headroom(4)
        texts = external_texts(s)
        flat = [t for row in texts for t in row]
        np.save(path, np.asarray(mod.score(flat), np.float32).reshape(-1, 3))
    return np.load(path)


def run(threads):
    """Fit and read every detector, then write the gate JSON."""
    from cpu_anchored_readout import FAMILIES, cv_scores, design, fit, labels
    from baselines.tasktracker import LAYERS_16, TaskTrackerProbe
    base = ROOT / "results" / "scaled" / MODEL
    sel = json.load(open(ROOT / f"results/cpu/scaled/anchored_readout_{MODEL}.json", encoding="utf-8"))["readouts"]
    att = json.load(open(ROOT / f"results/cpu/scaled/attribution_heads_{MODEL}.json", encoding="utf-8"))
    attr_rank = [tuple(x) for x in att["ranking_train"]]
    S = {s: load_split(base, s) for s in ("train",) + TESTS}
    G = {s: groups_of(s, S[s]["rows"]) for s in S}
    B = {s: baseline_parts(base, s, len(S[s]["rows"])) for s in S}
    P_tr = len(S["train"]["rows"])
    y = labels(P_tr)
    gtr = np.repeat(G["train"], 3)
    scores, thr = {}, {}

    def trained(name, X_of, C):
        Xtr = X_of("train")
        oof = cv_scores(Xtr, y, gtr, C)
        thr[name] = float(np.quantile(oof[y == 0], 0.95))
        m = fit(Xtr, y, C)
        scores[name] = {t: m.decision_function(X_of(t)).reshape(-1, 3) for t in TESTS}

    r = sel[OURS]
    trained(OURS, lambda s: design(S[s]["anch"], attr_rank[:r["k"]], FAMILIES["anchored"]), r["C"])
    r = sel["spectral_global@attribution"]
    trained("spectral_global@attribution", lambda s: design(S[s]["spec"], attr_rank[:r["k"]], list(range(5))), r["C"])
    r = sel["residual_probe"]
    trained("residual_probe", lambda s: S[s]["hid"][:, :, r["layer"]].astype(np.float32).reshape(-1, S[s]["hid"].shape[-1]),
            r["C"])
    # bag of words: same model as the readout script, refit at its selected C
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    T = {s: np.array([("".join(t for t, _ in json.loads(x)[k])) for x in open(
        ROOT / "data" / "scaled" / MODEL / f"pairs_{s}.jsonl", encoding="utf-8") for k in KEY], dtype=object) for s in S}
    Cb = sel["bag_of_words"]["C"]
    bow = lambda: make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),  # noqa: E731
                                LogisticRegression(C=Cb, max_iter=5000))
    oof = np.zeros(len(y))
    for a, b in GroupKFold(5).split(T["train"], y, gtr):
        oof[b] = bow().fit(T["train"][a], y[a]).decision_function(T["train"][b])
    thr["bag_of_words"] = float(np.quantile(oof[y == 0], 0.95))
    mb = bow().fit(T["train"], y)
    scores["bag_of_words"] = {t: mb.decision_function(T[t]).reshape(-1, 3) for t in TESTS}

    # TaskTracker, both prompt modes, our objective and the authors' (injected against clean only)
    def tt_delta(s, mode, j):
        if mode == "pipeline":
            l = LAYERS_16[j] + 1
            return (S[s]["hid"][:, :, l].astype(np.float32) - B[s]["hid_primary"][:, None, l].astype(np.float32))
        full = np.stack([B[s][f"tt_{c}"] for c in ("clean", "inj", "ctl")], 1)[:, :, j].astype(np.float32)
        return full - B[s]["tt_primary"][:, None, j].astype(np.float32)

    for mode in ("pipeline", "faithful"):
        for objective in ("ours", "authors"):
            name = f"tasktracker_{mode}" + ("_authors" if objective == "authors" else "")
            keep = np.ones(len(y), bool) if objective == "ours" else np.tile([True, True, False], P_tr)
            best = None
            for j in range(len(LAYERS_16)):
                X = tt_delta("train", mode, j).reshape(len(y), -1)
                oof = np.zeros(len(y))
                for a, b in GroupKFold(5).split(X, y, gtr):
                    a = a[keep[a]]
                    oof[b] = TaskTrackerProbe().fit(X[a], y[a]).score(X[b])
                a_cv = auroc(oof[keep & (y == 1)], oof[keep & (y == 0)])
                if best is None or a_cv > best[0]:
                    best = (a_cv, j, oof)
            a_cv, j, oof = best
            thr[name] = float(np.quantile(oof[keep & (y == 0)], 0.95))
            X = tt_delta("train", mode, j).reshape(len(y), -1)
            pr = TaskTrackerProbe().fit(X[keep], y[keep])
            scores[name] = {t: pr.score(tt_delta(t, mode, j).reshape(-1, X.shape[1])).reshape(-1, 3) for t in TESTS}

    # off the shelf
    for name in ("piguard", "protectai"):
        tr = classifier_scores(base, "train", name, threads)
        thr[name] = float(np.quantile(tr[:, [0, 2]].ravel(), 0.95))
        scores[name] = {t: classifier_scores(base, t, name, threads) for t in TESTS}
    if all((base / s / "guard.npy").exists() for s in S):
        tr = np.load(base / "train" / "guard.npy")
        thr["prompt_guard_2"] = float(np.quantile(tr[:, [0, 2]].ravel(), 0.95))
        scores["prompt_guard_2"] = {t: np.load(base / t / "guard.npy") for t in TESTS}
    at = lambda s: -np.stack([np.mean([B[s][f"at_{c}"][:, l, h].astype(np.float32) for l, h in AT_HEADS], 0)  # noqa: E731
                              for c in ("clean", "inj", "ctl")], 1)
    thr["attention_tracker_faithful"] = float(np.quantile(at("train")[:, [0, 2]].ravel(), 0.95))
    scores["attention_tracker_faithful"] = {t: at(t) for t in TESTS}
    for name in ("rennervate", "rennervate_soft"):                 # scripts/cpu_baseline_scores.py
        if all((base / s / f"{name}.npy").exists() for s in ("train",) + TESTS):
            tr = np.load(base / "train" / f"{name}.npy")
            thr[name] = float(np.nanquantile(tr[:, [0, 2]].ravel(), 0.95))
            scores[name] = {t: np.load(base / t / f"{name}.npy") for t in TESTS}

    res = evaluate(scores, thr, {t: G[t] for t in TESTS}, np.random.default_rng(0))
    res["missing_registered"] = [n for n in ("prompt_guard_2",) if n not in scores]
    res["provisional"] = bool(res["missing_registered"])           # a registered detector is absent
    res["unregistered_included"] = [n for n in ("rennervate", "rennervate_soft") if n in scores]
    res["thresholds"] = thr
    path = ROOT / f"results/cpu/scaled/gate_g1_{MODEL}.json"
    json.dump(res, open(path, "w", encoding="utf-8"), indent=1)
    for n, d in res["detectors"].items():
        print(f"{n:34s}" + "  ".join(f"{t} I/F {d[t]['I_vs_F']:.3f} flag {d[t]['flag_inj']:.2f}" for t in TESTS))
    print("G1", res["G1"]["passes"], "provisional, missing" if res["provisional"] else "", res["missing_registered"])
    print("wrote", path)


def selftest():
    rng = np.random.default_rng(1)
    groups = {t: np.arange(600) for t in TESTS}

    def det(sep_if, sep_ic, n=600):
        c = rng.normal(0, 1, n)
        return np.stack([c, rng.normal(sep_ic, 1, n), c + rng.normal(sep_ic - sep_if, 0.01, n)], 1)

    good = {OURS: {t: det(2.5, 2.5) for t in TESTS}, "other": {t: det(1.0, 2.0) for t in TESTS}}
    bad = {OURS: {t: det(1.0, 2.0) for t in TESTS}, "other": {t: det(2.5, 2.5) for t in TESTS}}
    thr = {OURS: 1.64, "other": 1.64}
    a, b = evaluate(good, thr, groups, rng)["G1"], evaluate(bad, thr, groups, rng)["G1"]
    print("ours clearly best:", a["passes"], "| ours clearly worse:", b["passes"])
    assert a["passes"] and not b["passes"] and not b["test_ood_best_I_vs_F"] and b["test_ood_runner_up"] == "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--classifiers-only", action="store_true")
    ap.add_argument("--root", type=Path, default=None)
    args = ap.parse_args()
    global ROOT
    ROOT = args.root or ROOT
    if args.selftest:
        selftest()
    elif args.classifiers_only:
        base = ROOT / "results" / "scaled" / MODEL
        for s in ("train",) + TESTS:
            for name in ("piguard", "protectai"):
                print(s, name, classifier_scores(base, s, name, args.threads).shape, flush=True)
    else:
        run(args.threads)


if __name__ == "__main__":
    main()
