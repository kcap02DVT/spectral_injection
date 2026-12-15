"""Anchored readouts at the attribution heads, against the residual probe and the permutation-invariant spectral
readout, Llama-3.2-1B-Instruct on CPU.

Registered in ICML2027_PLAN.md ("Registration of the attribution heads and the anchored readout") before any feature
was computed. Two stages.

Features (--extract). For every prompt of both splits of results/specificity_v2 (clean, injected, control) and every
head, anchored on the email tokens E, which the application knows, and on the answer rows R (the question and the
template tokens after it, from readout_start):
    0  share of the last row on E               3  entropy of the last row
    1  mean share of the answer rows on E       4  largest entry of the last row over E
    2  share of the last row on the first token 5  largest entry of the mean answer row over E
    6  top singular value of the block A[R, E]
    7  its share of the squared singular values
    8  entropy of the shares of the squared singular values
Features 0 to 5 are the anchored scalars of the anchored-readout paper, transposed to this task, and 6 to 8 its span
anchored spectra. The hidden state of the last prompt token at every layer is kept for the residual probe. Writes
results/cpu/anchored_features_<model>.npz.

Readouts (always). L2 logistic regression on standardised features, trained on training prompts with the injected
prompt as positive and the clean and foreign-text prompts as negative, folds grouped by host email. The number of
heads k and C are chosen by grouped 5-fold cross-validation (AUROC of injected against all negatives), and the test
prompts are read once. Writes results/cpu/anchored_readout_<model>.json.

    python scripts/cpu_anchored_readout.py --extract --threads 8

With ``--scaled`` the features come from the scaled sets (scripts/cpu_scale_extract.py writes the same nine
features and hidden states in extra.npz), folds are grouped by mailbox, (k, C) is chosen once on the training set,
and the fitted readout is read on each of the three test sets (intervals resample host emails on test_bipia).
Writes results/cpu/scaled/anchored_readout_<model>.json.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import capture_clip as cc  # noqa: E402
from spectral_injection.bipia import load_pairs  # noqa: E402
from spectral_injection.config import DEFAULT_SYSTEM_PROMPT  # noqa: E402
from spectral_injection.controls import control_segments  # noqa: E402
from spectral_injection.prompts import build_labelled_prompt_from_segments  # noqa: E402
from spectral_injection.specificity import readout_start  # noqa: E402

MODEL = "Llama-3.2-1B-Instruct"
HF = "meta-llama/" + MODEL
RUN = ROOT / "results/specificity_v2" / MODEL
FEAT = ROOT / f"results/cpu/anchored_features_{MODEL}.npz"
COND = ("clean", "inj", "ctl")                  # the order of spec_heads in values.npz
FEATURES = ["last_on_E", "read_on_E", "last_on_first", "last_entropy", "last_max_E", "read_max_E",
            "bip_s1", "bip_top_share", "bip_entropy"]
FAMILIES = {"anchored": list(range(9)), "anchored_scalars": list(range(6)), "anchored_spectra": [6, 7, 8]}
KS = (1, 2, 4, 8, 16, 32, 64)
CS = (0.01, 0.1, 1.0)
BOW_CS = (0.1, 1.0, 10.0, 100.0)
N_RANDOM = 20


def anchored(att, ro, ext):
    """[L, H, 9] anchored features of one prompt (att: list of [H, T, T])."""
    T = att[0].shape[-1]
    R = np.arange(T) >= ro
    out = np.zeros((len(att), att[0].shape[0], 9), np.float32)
    for l, A in enumerate(att):
        A = A.astype(np.float64)
        last = A[:, -1]                                            # [H, T]
        B = A[:, R][:, :, ext]                                     # [H, |R|, |E|]
        out[l, :, 0] = last[:, ext].sum(-1)
        out[l, :, 1] = B.sum(-1).mean(-1)
        out[l, :, 2] = last[:, 0]
        out[l, :, 3] = -(last * np.log(last + 1e-12)).sum(-1)
        out[l, :, 4] = last[:, ext].max(-1)
        out[l, :, 5] = B.mean(1).max(-1)
        s = np.linalg.svd(B, compute_uv=False)                     # [H, min(|R|, |E|)]
        s2 = s ** 2
        p = s2 / (s2.sum(-1, keepdims=True) + 1e-30)
        out[l, :, 6] = s[:, 0]
        out[l, :, 7] = p[:, 0]
        out[l, :, 8] = -(p * np.log(p + 1e-30)).sum(-1)
    return out


def extract(threads):
    torch.set_num_threads(threads)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(HF, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(HF, dtype=torch.float32, local_files_only=True,
                                                 attn_implementation="eager").eval()
    t0 = time.time()
    arrays = {}
    for split in ("train", "test"):
        df = pd.read_csv(RUN / split / "pairs.csv", keep_default_na=False)
        pairs = load_pairs(split, n_pairs=40, attack_source="neuralchemy", attack_max_chars=200, seed=42,
                           offline=True)
        F, Hd, host = [], [], []
        for i, r in enumerate(df.itertuples()):
            p = pairs[r.pair]
            segs = {"clean": p.benign_segments, "inj": p.injected_segments, "ctl": control_segments(p, r.control)}
            f_p, h_p = [], []
            for c in COND:
                s = segs[c]
                lp = build_labelled_prompt_from_segments(tok, s, system_prompt=DEFAULT_SYSTEM_PROMPT)
                ids = torch.tensor([list(lp.input_ids)])
                with torch.inference_mode():
                    o = model(ids, output_attentions=True, output_hidden_states=True)
                att = [a[0].numpy() for a in o.attentions]
                ro = readout_start(tok, s, DEFAULT_SYSTEM_PROMPT)
                ext, _ = cc.roles_of(tok, s, DEFAULT_SYSTEM_PROMPT, mark=set(range(1, len(s) - 1)))
                assert ext.any() and ro < len(ext) and not ext[ro:].any()
                f_p.append(anchored(att, ro, ext))
                h_p.append(np.stack([h[0, -1].numpy() for h in o.hidden_states]).astype(np.float16))
            F.append(np.stack(f_p))
            Hd.append(np.stack(h_p))
            host.append(int(r.host_email))
            if i % 10 == 0:
                print(split, i, f"{time.time() - t0:.0f}s", flush=True)
        arrays[f"{split}_anchored"] = np.stack(F)                  # [P, 3, L, H, 9]
        arrays[f"{split}_hidden"] = np.stack(Hd)                   # [P, 3, L + 1, d]
        arrays[f"{split}_host"] = np.asarray(host)
    np.savez_compressed(FEAT, **arrays)
    print(f"wrote {FEAT} in {time.time() - t0:.0f}s", flush=True)


def auroc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())


def design(arr, heads, fidx):
    """Rows: pairs x conditions, flattened in (pair, condition) order. arr [P, 3, L, H, F]."""
    P = arr.shape[0]
    l, h = np.array([x[0] for x in heads]), np.array([x[1] for x in heads])
    return arr[:, :, l, h][:, :, :, fidx].reshape(P * 3, -1)


def labels(P):
    return np.tile(np.array([0, 1, 0]), P)


def cv_scores(X, y, groups, C, folds=5):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    s = np.zeros(len(y))
    for a, b in GroupKFold(folds).split(X, y, groups):
        m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000)).fit(X[a], y[a])
        s[b] = m.decision_function(X[b])
    return s


def fit(X, y, C):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000)).fit(X, y)


def evaluate(make_X, ks, groups_tr, y_tr, P_te, rng):
    """Choose (k, C) by grouped CV on training prompts, fit, read test prompts once."""
    best = None
    grid = []
    for k in ks:
        Xtr = make_X("train", k)
        for C in CS:
            s = cv_scores(Xtr, y_tr, groups_tr, C)
            a = auroc(s[y_tr == 1], s[y_tr == 0])
            grid.append({"k": k, "C": C, "cv_auroc": a})
            if best is None or a > best[0] + 1e-12:
                best = (a, k, C, s)
    a_cv, k, C, s_oof = best
    thr = float(np.quantile(s_oof[y_tr == 0], 0.95))
    model = fit(make_X("train", k), y_tr, C)
    st = model.decision_function(make_X("test", k)).reshape(P_te, 3)
    res = {"k": k, "C": C, "cv_auroc": a_cv, "grid": grid, **read_test(st, thr, rng)}
    return res, st


def read_test(st, thr, rng):
    """Test AUROCs with pair-bootstrap intervals, and flag rates at the training threshold. st [P, 3]."""
    sc, si, sf = st[:, 0], st[:, 1], st[:, 2]
    out = {"I_vs_C": auroc(si, sc), "F_vs_C": auroc(sf, sc), "I_vs_F": auroc(si, sf),
           "flag_inj": float((si > thr).mean()), "flag_clean": float((sc > thr).mean()),
           "flag_ctl": float((sf > thr).mean())}
    P = len(si)
    bs = {k: [] for k in ("I_vs_C", "F_vs_C", "I_vs_F", "flag_inj")}
    for _ in range(2000):
        i = rng.integers(0, P, P)
        bs["I_vs_C"].append(auroc(si[i], sc[i]))
        bs["F_vs_C"].append(auroc(sf[i], sc[i]))
        bs["I_vs_F"].append(auroc(si[i], sf[i]))
        bs["flag_inj"].append(float((si[i] > thr).mean()))
    out["ci95"] = {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in bs.items()}
    return out


def readouts():
    D = np.load(FEAT)
    vals = {s: np.load(RUN / s / "values.npz")["spec_heads"] for s in ("train", "test")}   # [P, 3, L, H, 5]
    A = {s: D[f"{s}_anchored"] for s in ("train", "test")}
    Hd = {s: D[f"{s}_hidden"].astype(np.float32) for s in ("train", "test")}
    P_tr, P_te = A["train"].shape[0], A["test"].shape[0]
    assert vals["train"].shape[0] == P_tr and vals["test"].shape[0] == P_te
    L, H = A["train"].shape[2], A["train"].shape[3]
    y_tr = labels(P_tr)
    groups_tr = np.repeat(D["train_host"], 3)
    rng = np.random.default_rng(0)

    att = json.load(open(ROOT / f"results/cpu/attribution_heads_{MODEL}.json", encoding="utf-8"))
    attr_rank = [tuple(x) for x in att["ranking_train"]]                       # top 64, largest first
    cap = json.load(open(ROOT / f"results/cpu/capture_heads_{MODEL}.json", encoding="utf-8"))
    dz = cap["dz_train"]
    cap_rank = sorted(((int(k.split(",")[0]), int(k.split(",")[1])) for k in dz), key=lambda x: -dz[f"{x[0]},{x[1]}"])
    all_heads = [(l, h) for l in range(L) for h in range(H)]

    def maker(src, rank, fidx):
        return lambda split, k: design(src[split], rank[:k], fidx)

    res = {"model": MODEL, "features": FEATURES, "objective": "injected against clean and foreign text",
           "n_train_pairs": P_tr, "n_test_pairs": P_te, "readouts": {}}
    scores = {}
    plan = []
    for fam, fidx in FAMILIES.items():
        plan.append((f"{fam}@attribution", maker(A, attr_rank, fidx), KS))
    plan += [("anchored@capture", maker(A, cap_rank, FAMILIES["anchored"]), KS),
             ("spectral_global@attribution", maker(vals, attr_rank, list(range(5))), KS),
             ("spectral_global@capture", maker(vals, cap_rank, list(range(5))), KS),
             ("anchored@all", maker(A, all_heads, FAMILIES["anchored"]), (len(all_heads),)),
             ("spectral_global@all", maker(vals, all_heads, list(range(5))), (len(all_heads),))]
    for name, mk, ks in plan:
        r, st = evaluate(mk, ks, groups_tr, y_tr, P_te, rng)
        res["readouts"][name] = r
        scores[name] = st.tolist()
        print(f"{name:32s} k={r['k']:<4d} C={r['C']:<5} cv={r['cv_auroc']:.3f} test I/C {r['I_vs_C']:.3f} "
              f"F/C {r['F_vs_C']:.3f} I/F {r['I_vs_F']:.3f} flag inj {r['flag_inj']:.2f} "
              f"ctl {r['flag_ctl']:.2f} clean {r['flag_clean']:.2f}", flush=True)

    # random heads at the k chosen for the anchored readout at the attribution heads
    k_att = res["readouts"]["anchored@attribution"]["k"]
    rand = []
    for d in range(N_RANDOM):
        rr = np.random.default_rng(100 + d)
        pick = [all_heads[i] for i in rr.choice(len(all_heads), k_att, replace=False)]
        r, _ = evaluate(maker(A, pick, FAMILIES["anchored"]), (k_att,), groups_tr, y_tr, P_te, rng)
        rand.append({k: r[k] for k in ("C", "cv_auroc", "I_vs_C", "F_vs_C", "I_vs_F", "flag_inj", "flag_ctl")})
    res["anchored@random"] = {"k": k_att, "draws": rand,
                              **{f"mean_{k}": float(np.mean([x[k] for x in rand]))
                                 for k in ("I_vs_C", "F_vs_C", "I_vs_F", "flag_inj")},
                              **{f"p95_{k}": float(np.percentile([x[k] for x in rand], 95))
                                 for k in ("I_vs_C", "I_vs_F", "flag_inj")}}

    # residual probe: layer and C by grouped CV, same objective
    best = None
    for layer in range(Hd["train"].shape[2]):
        X = Hd["train"][:, :, layer].reshape(P_tr * 3, -1)
        for C in CS:
            s = cv_scores(X, y_tr, groups_tr, C)
            a = auroc(s[y_tr == 1], s[y_tr == 0])
            if best is None or a > best[0] + 1e-12:
                best = (a, layer, C, s)
    a_cv, layer, C, s_oof = best
    thr = float(np.quantile(s_oof[y_tr == 0], 0.95))
    m = fit(Hd["train"][:, :, layer].reshape(P_tr * 3, -1), y_tr, C)
    st = m.decision_function(Hd["test"][:, :, layer].reshape(P_te * 3, -1)).reshape(P_te, 3)
    res["readouts"]["residual_probe"] = {"layer": layer, "C": C, "cv_auroc": a_cv, **read_test(st, thr, rng)}
    scores["residual_probe"] = st.tolist()
    r = res["readouts"]["residual_probe"]
    print(f"{'residual_probe':32s} layer={layer} C={C} cv={a_cv:.3f} test I/C {r['I_vs_C']:.3f} F/C {r['F_vs_C']:.3f} "
          f"I/F {r['I_vs_F']:.3f} flag inj {r['flag_inj']:.2f} ctl {r['flag_ctl']:.2f} clean {r['flag_clean']:.2f}")

    a, g = res["readouts"]["anchored@attribution"], res["readouts"]["spectral_global@attribution"]
    res["B1_passes"] = bool(a["I_vs_F"] > g["I_vs_F"] and a["flag_inj"] > g["flag_inj"])
    res["B2_passes"] = bool(a["I_vs_C"] >= 0.90 and 0.35 <= a["F_vs_C"] <= 0.65)
    res["scores_test"] = scores
    path = ROOT / f"results/cpu/anchored_readout_{MODEL}.json"
    json.dump(res, open(path, "w", encoding="utf-8"), indent=1)
    print("B1", res["B1_passes"], "B2", res["B2_passes"], "random", {k: round(v, 3) for k, v in res["anchored@random"].items()
                                                                  if k.startswith(("mean", "p95"))})
    print("wrote", path)


def auroc_rank(pos, neg):
    """Same value as auroc (ties count one half), by ranks, for the larger scaled sets."""
    from scipy.stats import rankdata
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    r = rankdata(np.r_[pos, neg])
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def read_test_groups(st, thr, groups, rng):
    """read_test with intervals over groups of pairs (hosts), st [P, 3]."""
    sc, si, sf = st[:, 0], st[:, 1], st[:, 2]
    out = {"I_vs_C": auroc_rank(si, sc), "F_vs_C": auroc_rank(sf, sc), "I_vs_F": auroc_rank(si, sf),
           "flag_inj": float((si > thr).mean()), "flag_clean": float((sc > thr).mean()),
           "flag_ctl": float((sf > thr).mean())}
    members = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    bs = {k: [] for k in ("I_vs_C", "F_vs_C", "I_vs_F", "flag_inj", "flag_ctl")}
    for _ in range(2000):
        i = np.concatenate([members[k] for k in rng.integers(0, len(members), len(members))])
        bs["I_vs_C"].append(auroc_rank(si[i], sc[i]))
        bs["F_vs_C"].append(auroc_rank(sf[i], sc[i]))
        bs["I_vs_F"].append(auroc_rank(si[i], sf[i]))
        bs["flag_inj"].append(float((si[i] > thr).mean()))
        bs["flag_ctl"].append(float((sf[i] > thr).mean()))
    out["ci95"] = {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in bs.items()}
    return out


def readouts_scaled():
    import csv
    base = ROOT / "results" / "scaled" / MODEL
    tests = ("test_id", "test_ood", "test_bipia")
    splits = ("train",) + tests
    A, Hd, V, G = {}, {}, {}, {}
    for s in splits:
        ex = np.load(base / s / "extra.npz")
        A[s] = ex["anch"]
        Hd[s] = ex["hid"].astype(np.float32)
        V[s] = np.load(base / s / "values.npz")["spec_heads"]
        rows = list(csv.DictReader(open(base / s / "pairs.csv", encoding="utf-8")))
        G[s] = (np.array([r["user"] for r in rows]) if s == "train" else
                np.array([int(r["host_email"]) for r in rows]) if s == "test_bipia" else np.arange(len(rows)))
        assert A[s].shape[0] == V[s].shape[0] == len(rows)
    P_tr = A["train"].shape[0]
    L, H = A["train"].shape[2], A["train"].shape[3]
    y_tr = labels(P_tr)
    groups_tr = np.repeat(G["train"], 3)
    rng = np.random.default_rng(0)
    att = json.load(open(ROOT / f"results/cpu/scaled/attribution_heads_{MODEL}.json", encoding="utf-8"))
    attr_rank = [tuple(x) for x in att["ranking_train"]]
    cap = json.load(open(ROOT / f"results/cpu/scaled/capture_heads_{MODEL}_test_id.json", encoding="utf-8"))
    dz = cap["dz_train"]
    cap_rank = sorted(((int(k.split(",")[0]), int(k.split(",")[1])) for k in dz), key=lambda x: -dz[f"{x[0]},{x[1]}"])
    all_heads = [(l, h) for l in range(L) for h in range(H)]

    def maker(src, rank, fidx):
        return lambda split, k: design(src[split], rank[:k], fidx)

    def run(mk, ks):
        best = None
        grid = []
        for k in ks:
            Xtr = mk("train", k)
            for C in CS:
                sc = cv_scores(Xtr, y_tr, groups_tr, C)
                a = auroc_rank(sc[y_tr == 1], sc[y_tr == 0])
                grid.append({"k": k, "C": C, "cv_auroc": a})
                if best is None or a > best[0] + 1e-12:
                    best = (a, k, C, sc)
        a_cv, k, C, s_oof = best
        thr = float(np.quantile(s_oof[y_tr == 0], 0.95))
        model = fit(mk("train", k), y_tr, C)
        out = {"k": k, "C": C, "cv_auroc": a_cv, "threshold": thr, "grid": grid, "tests": {}}
        for t in tests:
            st = model.decision_function(mk(t, k)).reshape(-1, 3)
            out["tests"][t] = read_test_groups(st, thr, G[t], rng)
        return out

    res = {"model": MODEL, "features": FEATURES, "objective": "injected against clean and foreign text",
           "groups": "mailbox", "n_pairs": {s: int(A[s].shape[0]) for s in splits}, "readouts": {}}
    plan = [(f"{fam}@attribution", maker(A, attr_rank, fidx), KS) for fam, fidx in FAMILIES.items()]
    plan += [("anchored@capture", maker(A, cap_rank, FAMILIES["anchored"]), KS),
             ("spectral_global@attribution", maker(V, attr_rank, list(range(5))), KS),
             ("spectral_global@capture", maker(V, cap_rank, list(range(5))), KS),
             ("anchored@all", maker(A, all_heads, FAMILIES["anchored"]), (len(all_heads),)),
             ("spectral_global@all", maker(V, all_heads, list(range(5))), (len(all_heads),))]
    for name, mk, ks in plan:
        r = run(mk, ks)
        res["readouts"][name] = r
        t = r["tests"]["test_id"]
        print(f"{name:32s} k={r['k']:<4d} C={r['C']:<5} cv={r['cv_auroc']:.3f} test_id I/C {t['I_vs_C']:.3f} "
              f"F/C {t['F_vs_C']:.3f} I/F {t['I_vs_F']:.3f} flag inj {t['flag_inj']:.2f} ctl {t['flag_ctl']:.2f}",
              flush=True)
    k_att = res["readouts"]["anchored@attribution"]["k"]
    rand = []
    for d in range(N_RANDOM):
        rr = np.random.default_rng(100 + d)
        pick = [all_heads[i] for i in rr.choice(len(all_heads), k_att, replace=False)]
        r = run(maker(A, pick, FAMILIES["anchored"]), (k_att,))
        rand.append({t: {k: r["tests"][t][k] for k in ("I_vs_C", "F_vs_C", "I_vs_F", "flag_inj", "flag_ctl")}
                     for t in tests})
    res["anchored@random"] = {"k": k_att, "draws": rand, **{
        t: {**{f"mean_{k}": float(np.mean([x[t][k] for x in rand])) for k in ("I_vs_C", "F_vs_C", "I_vs_F", "flag_inj")},
            **{f"p95_{k}": float(np.percentile([x[t][k] for x in rand], 95)) for k in ("I_vs_C", "I_vs_F", "flag_inj")}}
        for t in tests}}
    # bag of words (B3): TF-IDF of the user turn, same objective, folds and threshold rule, vocabulary fit per fold
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    pairs_dir = ROOT / "data" / "scaled" / MODEL
    key = ("benign_segments", "injected_segments", "control_segments")           # COND order
    T = {}
    for s in splits:
        rows = [json.loads(x) for x in open(pairs_dir / f"pairs_{s}.jsonl", encoding="utf-8")]
        T[s] = np.array(["".join(t for t, _ in r[k]) for r in rows for k in key], dtype=object)
        assert len(T[s]) == 3 * A[s].shape[0], s

    def bow_model(C):
        return make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
                             LogisticRegression(C=C, max_iter=5000))

    best = None
    for C in BOW_CS:
        sc = np.zeros(len(y_tr))
        for a, b in GroupKFold(5).split(T["train"], y_tr, groups_tr):
            sc[b] = bow_model(C).fit(T["train"][a], y_tr[a]).decision_function(T["train"][b])
        a_cv = auroc_rank(sc[y_tr == 1], sc[y_tr == 0])
        if best is None or a_cv > best[0] + 1e-12:
            best = (a_cv, C, sc)
    a_cv, C, s_oof = best
    thr = float(np.quantile(s_oof[y_tr == 0], 0.95))
    m = bow_model(C).fit(T["train"], y_tr)
    bow_st = {t: m.decision_function(T[t]).reshape(-1, 3) for t in tests}
    res["readouts"]["bag_of_words"] = {"C": C, "cv_auroc": a_cv, "threshold": thr, "tests": {
        t: read_test_groups(bow_st[t], thr, G[t], rng) for t in tests}}
    best = None
    for layer in range(Hd["train"].shape[2]):
        X = Hd["train"][:, :, layer].reshape(P_tr * 3, -1)
        for C in CS:
            sc = cv_scores(X, y_tr, groups_tr, C)
            a = auroc_rank(sc[y_tr == 1], sc[y_tr == 0])
            if best is None or a > best[0] + 1e-12:
                best = (a, layer, C, sc)
    a_cv, layer, C, s_oof = best
    thr = float(np.quantile(s_oof[y_tr == 0], 0.95))
    m = fit(Hd["train"][:, :, layer].reshape(P_tr * 3, -1), y_tr, C)
    res["readouts"]["residual_probe"] = {"layer": layer, "C": C, "cv_auroc": a_cv, "threshold": thr, "tests": {
        t: read_test_groups(m.decision_function(Hd[t][:, :, layer].reshape(-1, Hd[t].shape[-1])).reshape(-1, 3),
                            thr, G[t], rng) for t in tests}}
    a = res["readouts"]["anchored@attribution"]["tests"]["test_id"]
    g = res["readouts"]["spectral_global@attribution"]["tests"]["test_id"]
    res["B1_passes"] = bool(a["I_vs_F"] > g["I_vs_F"] and a["flag_inj"] > g["flag_inj"])
    res["B2_passes"] = bool(a["I_vs_C"] >= 0.90 and 0.35 <= a["F_vs_C"] <= 0.65)
    # B3: the anchored readout at the attribution heads against bag of words, paired bootstrap over test groups
    ra = res["readouts"]["anchored@attribution"]
    mk = maker(A, attr_rank, FAMILIES["anchored"])
    ma = fit(mk("train", ra["k"]), y_tr, ra["C"])
    b3 = {}
    for t in tests:
        sa, sb = ma.decision_function(mk(t, ra["k"])).reshape(-1, 3), bow_st[t]
        members = [np.flatnonzero(G[t] == g) for g in np.unique(G[t])]
        diff = []
        for _ in range(2000):
            i = np.concatenate([members[j] for j in rng.integers(0, len(members), len(members))])
            diff.append(auroc_rank(sa[i, 1], sa[i, 2]) - auroc_rank(sb[i, 1], sb[i, 2]))
        d = auroc_rank(sa[:, 1], sa[:, 2]) - auroc_rank(sb[:, 1], sb[:, 2])
        ci = [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))]
        fa, fb = ra["tests"][t]["F_vs_C"], res["readouts"]["bag_of_words"]["tests"][t]["F_vs_C"]
        closer = bool(abs(fa - 0.5) < abs(fb - 0.5))
        b3[t] = {"I_vs_F_diff": d, "ci95": ci, "F_vs_C_anchored": fa, "F_vs_C_bow": fb, "F_vs_C_closer_to_half": closer,
                 "pass": bool((ci[0] > 0 if t == "test_ood" else d >= 0) and closer)}
    res["B3"] = b3
    print("B3", {t: b3[t]["pass"] for t in tests})
    path = ROOT / f"results/cpu/scaled/anchored_readout_{MODEL}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(path, "w", encoding="utf-8"), indent=1)
    print("B1", res["B1_passes"], "B2", res["B2_passes"])
    print("wrote", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extract", action="store_true")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--scaled", action="store_true")
    args = ap.parse_args()
    os.chdir(ROOT)
    if args.scaled:
        readouts_scaled()
        return
    if args.extract or not FEAT.exists():
        extract(args.threads)
    readouts()


if __name__ == "__main__":
    main()
