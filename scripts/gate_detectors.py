"""Every detector of the small-model gate, trained and read the same way on any set of pairs (scripts/cpu_gate_g1.py
for the scaled email sets, scripts/cpu_gate_g2.py for the benchmark tasks and the transfer from email).

A set on disk is a Split: a results folder written by scripts/cpu_scale_extract.py --consolidate (extra.npz,
values.npz, pairs.csv) and scripts/cpu_baseline_pass.py (baseline_parts/), with its pairs_<set>.jsonl. Trained
detectors use the readout protocol: injected prompts against clean and foreign-text prompts, folds grouped by the
split's group column, threshold at the 0.95 quantile of out-of-fold training negatives. Hyperparameters are either
given (the selection the scaled readout made) or selected here on the training split with the readout's grids and
rule (grouped cross-validated AUROC of injected against the rest). Off-the-shelf detectors score the external text
(segments 1..n-2) and take the 0.95 quantile of their training negatives as threshold.
"""
import csv
import json
import os
from functools import cached_property
from pathlib import Path

import numpy as np

KEY = ("benign_segments", "injected_segments", "control_segments")
COND = ("clean", "inj", "ctl")
OURS = "anchored@attribution"
OURS_ALL = "anchored@all"         # registered 16 December 2026: the nine anchored features of every head, C on train
OURS_VAL = "values@external"     # registered 16 December 2026: every head's weighted values over the external content
OURS_SET = (OURS, OURS_ALL, OURS_VAL)   # each is read as ours against the registered detectors, never another
MATCHED = ("whole_outputs@all", "resid@all")   # matched-capacity comparators of OURS_VAL: reported, never competitors
NOT_COMPETING = OURS_SET + MATCHED
AT_HEADS = ((6, 18), (6, 27))   # selected by scripts/cpu_attention_tracker.py at k = 4, as in cpu_scale_detect.AT_HEADS
N_BOOT = 2000
REGISTERED = (OURS, "spectral_global@attribution", "residual_probe", "bag_of_words", "tasktracker_pipeline",
              "tasktracker_pipeline_authors", "tasktracker_faithful", "tasktracker_faithful_authors", "piguard",
              "protectai", "prompt_guard_2", "attention_tracker_faithful")
CLASSIFIERS = {"piguard": "piguard", "protectai": "protectai", "prompt_guard_2": "prompt_guard2"}   # name: port module


class Split:
    """One set of pairs. group: the pairs.csv column that folds and bootstraps group by (None: one group per pair)."""

    def __init__(self, res_dir, pairs, group=None, cast=str):
        self.dir, self.pairs = res_dir, pairs
        self.rows = list(csv.DictReader(open(res_dir / "pairs.csv", encoding="utf-8")))
        self.P = len(self.rows)
        self.groups = np.array([cast(r[group]) for r in self.rows]) if group else np.arange(self.P)

    @cached_property
    def extra(self):
        return np.load(self.dir / "extra.npz")

    @cached_property
    def anch(self):
        return self.extra["anch"]

    @cached_property
    def hid(self):
        return self.extra["hid"]

    @cached_property
    def heads(self):
        """{"ext", "all"}: [P, 3, L*H*D] float32 head outputs of scripts/cpu_head_outputs.py in condition order, or
        None when the split has none. Read from <set>/../heads_pod/heads_<set>.npz (the scaled email sets), from
        <set>/heads/<i>.npz, or from the mirror of the GPU pass, results/bench_pod/bench/... /<set>/heads/<i>.npz."""
        d = Path(self.dir)
        cons = d.parent / "heads_pod" / f"heads_{d.name}.npz"
        if cons.exists():
            z = np.load(cons)
            return {k: np.stack([z[f"{k}_{c}"] for c in COND], 1).reshape(self.P, 3, -1).astype(np.float32)
                    for k in ("ext", "all")}
        cands = [d / "heads"]
        parts = d.parts
        if "results" in parts:
            i = len(parts) - 1 - parts[::-1].index("results")
            if parts[i + 1:i + 2] == ("bench",):
                cands.append(Path(*parts[:i + 1], "bench_pod", *parts[i + 1:]) / "heads")
        for h in cands:
            if h.is_dir():
                files = [h / f"{i:05d}.npz" for i in range(self.P)]
                missing = [f.name for f in files if not f.exists()]
                assert not missing, f"{h}: {len(missing)} head outputs missing"
                out = {k: np.zeros((self.P, 3, 0), np.float32) for k in ("ext", "all")}
                for k in out:
                    rows = []
                    for f in files:
                        with np.load(f) as z:
                            rows.append(np.stack([z[f"{k}_{c}"] for c in COND]).reshape(3, -1))
                    out[k] = np.stack(rows).astype(np.float32)
                return out
        return None

    @cached_property
    def spec(self):
        return np.load(self.dir / "values.npz")["spec_heads"]

    @cached_property
    def parts(self):
        files = [self.dir / "baseline_parts" / f"{i:05d}.npz" for i in range(self.P)]
        missing = [f.name for f in files if not f.exists()]
        assert not missing, f"{self.dir}: {len(missing)} baseline parts missing"
        Z = [np.load(f) for f in files]
        return {k: np.stack([z[k] for z in Z]) for k in Z[0].files}

    @cached_property
    def jsonl(self):
        rows = [json.loads(x) for x in open(self.pairs, encoding="utf-8")]
        assert len(rows) == self.P, (self.pairs, len(rows), self.P)
        return rows

    @cached_property
    def texts(self):
        """User turn per pair and condition, flattened in (pair, condition) order."""
        return np.array(["".join(t for t, _ in r[k]) for r in self.jsonl for k in KEY], dtype=object)

    def external(self):
        return [["".join(t for t, _ in r[k][1:-1]) for k in KEY] for r in self.jsonl]

    def classifier(self, name, threads):
        """[P, 3] scores of an off-the-shelf classifier on the external text, cached in the results folder."""
        path = self.dir / f"{name}.npy"
        if name == "prompt_guard_2" and (self.dir / "guard.npy").exists():
            return np.load(self.dir / "guard.npy")       # scripts/cpu_scale_detect.py, the same protocol as the port
        if not path.exists():
            import torch
            torch.set_num_threads(threads)
            from baselines import _common
            mod = __import__(f"baselines.{CLASSIFIERS[name]}", fromlist=["score"])
            _common.require_headroom(4)
            flat = [t for row in self.external() for t in row]
            dev = os.environ.get("SI_CLASSIFIER_DEVICE", "cpu")      # PIGuard only; the default keeps the CPU
            if name == "piguard" and dev != "cpu":
                sc = mod.score(flat, mod.PIGuard(threads=threads, device=dev, batch_size=32))
            else:
                sc = mod.score(flat)
            np.save(path, np.asarray(sc, np.float32).reshape(-1, 3))
        return np.load(path)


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


def paired_key(ours):
    return "paired_I_vs_F_vs_ours" if ours == OURS else f"paired_I_vs_F_vs_{ours}"


def read(scores, thresholds, groups, rng, tests):
    """Metrics per detector and test set with group-bootstrap intervals, and the paired difference of injected
    against foreign-text AUROC between each of our readouts present and every registered detector."""
    names = list(scores)
    ours_present = [o for o in OURS_SET if o in scores]
    out = {"detectors": {}, **{paired_key(o): {} for o in ours_present}}
    for t in tests:
        idx = boot_sets(groups[t], rng)
        for n in names:
            st = scores[n][t]
            m = metrics(st, thresholds[n])
            bs = np.array([auroc(st[b, 1], st[b, 2]) for b in idx])
            m["I_vs_F_ci95"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
            fd = [float((st[b, 2] > thresholds[n]).mean() - (st[b, 0] > thresholds[n]).mean()) for b in idx]
            m["flag_ctl_minus_clean_ci95"] = [float(np.percentile(fd, 2.5)), float(np.percentile(fd, 97.5))]  # information
            out["detectors"].setdefault(n, {})[t] = m
        for o in ours_present:
            so = scores[o][t]
            for n in names:
                if n in OURS_SET:
                    continue
                sn = scores[n][t]
                d = [auroc(so[b, 1], so[b, 2]) - auroc(sn[b, 1], sn[b, 2]) for b in idx]
                out[paired_key(o)].setdefault(n, {})[t] = {
                    "diff": out["detectors"][o][t]["I_vs_F"] - out["detectors"][n][t]["I_vs_F"],
                    "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}
    return out


def _select(make_X, ks, y, gtr, cs):
    """The scaled readout's rule (scripts/cpu_anchored_readout.py readouts_scaled): the (k, C) with the largest grouped
    cross-validated AUROC of injected against the rest, earliest on ties."""
    from cpu_anchored_readout import auroc_rank, cv_scores
    best = None
    for k in ks:
        X = make_X(k)
        for C in cs:
            sc = cv_scores(X, y, gtr, C)
            a = auroc_rank(sc[y == 1], sc[y == 0])
            if best is None or a > best[0] + 1e-12:
                best = (a, k, C)
    return {"k": best[1], "C": best[2], "cv_auroc": best[0]}


def fit_detectors(train, tests, attr_rank, sel=None, threads=4, rennervate=False, compute_pg2=True, at_heads=AT_HEADS,
                  tt_layers=None):
    """Train every trained detector on train and read every detector on tests ({name: Split}).
    sel: {readout name: {"k", "C"} or {"layer", "C"} or {"C"}} as in the scaled readout JSON, or None to select
    here on train. compute_pg2=False reads Prompt Guard 2 only where every split has guard.npy (the scaled detect
    step) and leaves it out otherwise. at_heads: the Attention Tracker heads of the model (default the 1B's, from
    scripts/cpu_attention_tracker.py; other models: its --select-only output). tt_layers: the TaskTracker layers the
    baseline pass stored (default LAYERS_16, the 1B's; other models: baselines.tasktracker.layers_for(L)).
    Returns scores {detector: {test: [P, 3]}}, thresholds {detector: float} and the selection used."""
    from cpu_anchored_readout import BOW_CS, CS, FAMILIES, KS, cv_scores, design, fit, labels
    from baselines.tasktracker import LAYERS_16, TaskTrackerProbe
    tt_layers = tuple(tt_layers) if tt_layers is not None else LAYERS_16
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    S = {"train": train, **tests}
    names = list(tests)
    y = labels(train.P)
    gtr = np.repeat(train.groups, 3)
    scores, thr, used = {}, {}, {}

    def trained(name, X_of, C):
        Xtr = X_of("train")
        oof = cv_scores(Xtr, y, gtr, C)
        thr[name] = float(np.quantile(oof[y == 0], 0.95))
        m = fit(Xtr, y, C)
        scores[name] = {t: m.decision_function(X_of(t)).reshape(-1, 3) for t in names}

    ks = [k for k in KS if k <= len(attr_rank)]
    for name, src, fidx in ((OURS, "anch", FAMILIES["anchored"]), ("spectral_global@attribution", "spec", list(range(5)))):
        r = sel[name] if sel else _select(lambda k: design(getattr(train, src), attr_rank[:k], fidx), ks, y, gtr, CS)
        used[name] = {"k": r["k"], "C": r["C"]}
        for sp in S.values():
            assert np.isfinite(design(getattr(sp, src), attr_rank[:r["k"]], fidx)).all(),                 f"{name}: {sp.dir} has no value at some of the first {r['k']} heads (extracted with fewer --spectral-heads)"
        trained(name, lambda s: design(getattr(S[s], src), attr_rank[:r["k"]], fidx), r["C"])
    # anchored@all: every head, no ranking, C selected here on train by the same rule
    L, H = train.anch.shape[2], train.anch.shape[3]
    every = [(l, h) for l in range(L) for h in range(H)]
    for sp in S.values():
        assert np.isfinite(sp.anch).all(), f"{OURS_ALL}: {sp.dir} has non-finite anchored features"
    r = _select(lambda _: design(train.anch, every, FAMILIES["anchored"]), (len(every),), y, gtr, CS)
    used[OURS_ALL] = {"k": len(every), "C": r["C"], "cv_auroc": r["cv_auroc"]}
    trained(OURS_ALL, lambda s: design(S[s].anch, every, FAMILIES["anchored"]), r["C"])
    # values@external (registered 16 December 2026) and its matched-capacity comparators: every head and layer, no
    # selection, C from the gate grid by the same rule, read wherever every split has head outputs
    if all(sp.heads is not None for sp in S.values()):
        mats = {OURS_VAL: lambda s: S[s].heads["ext"], "whole_outputs@all": lambda s: S[s].heads["all"],
                "resid@all": lambda s: S[s].hid[:, :, 1:].astype(np.float32).reshape(S[s].P, 3, -1)}
        for name, X3 in mats.items():
            assert X3("train").shape[2] == mats[OURS_VAL]("train").shape[2], (name, "capacity differs")
            for sp in S:
                assert np.isfinite(X3(sp)).all(), f"{name}: {S[sp].dir} has non-finite features"
            r = _select(lambda _, X3=X3: X3("train").reshape(train.P * 3, -1), (0,), y, gtr, CS)
            used[name] = {"C": r["C"], "cv_auroc": r["cv_auroc"]}
            trained(name, lambda s, X3=X3: X3(s).reshape(S[s].P * 3, -1), r["C"])
    if sel:
        r = sel["residual_probe"]
    else:
        best = None
        for layer in range(train.hid.shape[2]):
            r = _select(lambda _: train.hid[:, :, layer].astype(np.float32).reshape(train.P * 3, -1), (layer,), y, gtr, CS)
            if best is None or r["cv_auroc"] > best["cv_auroc"] + 1e-12:
                best = {"layer": layer, "C": r["C"], "cv_auroc": r["cv_auroc"]}
        r = best
    used["residual_probe"] = {"layer": r["layer"], "C": r["C"]}
    trained("residual_probe", lambda s: S[s].hid[:, :, r["layer"]].astype(np.float32).reshape(-1, S[s].hid.shape[-1]),
            r["C"])

    def bow(C):
        return make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True), LogisticRegression(C=C, max_iter=5000))

    def bow_oof(C):
        oof = np.zeros(len(y))
        for a, b in GroupKFold(5).split(train.texts, y, gtr):
            oof[b] = bow(C).fit(train.texts[a], y[a]).decision_function(train.texts[b])
        return oof

    if sel:
        Cb, oof = sel["bag_of_words"]["C"], None
    else:
        from cpu_anchored_readout import auroc_rank
        best = None
        for C in BOW_CS:
            o = bow_oof(C)
            a = auroc_rank(o[y == 1], o[y == 0])
            if best is None or a > best[0] + 1e-12:
                best = (a, C, o)
        _, Cb, oof = best
    used["bag_of_words"] = {"C": Cb}
    oof = bow_oof(Cb) if oof is None else oof
    thr["bag_of_words"] = float(np.quantile(oof[y == 0], 0.95))
    mb = bow(Cb).fit(train.texts, y)
    scores["bag_of_words"] = {t: mb.decision_function(S[t].texts).reshape(-1, 3) for t in names}

    # TaskTracker, both prompt modes, our objective and the authors' (injected against clean only)
    def tt_delta(s, mode, j):
        if mode == "pipeline":
            l = tt_layers[j] + 1
            return S[s].hid[:, :, l].astype(np.float32) - S[s].parts["hid_primary"][:, None, l].astype(np.float32)
        full = np.stack([S[s].parts[f"tt_{c}"] for c in COND], 1)[:, :, j].astype(np.float32)
        return full - S[s].parts["tt_primary"][:, None, j].astype(np.float32)

    for mode in ("pipeline", "faithful"):
        for objective in ("ours", "authors"):
            name = f"tasktracker_{mode}" + ("_authors" if objective == "authors" else "")
            keep = np.ones(len(y), bool) if objective == "ours" else np.tile([True, True, False], train.P)
            best = None
            for j in range(len(tt_layers)):
                X = tt_delta("train", mode, j).reshape(len(y), -1)
                oof = np.zeros(len(y))
                for a, b in GroupKFold(5).split(X, y, gtr):
                    a = a[keep[a]]
                    oof[b] = TaskTrackerProbe().fit(X[a], y[a]).score(X[b])
                a_cv = auroc(oof[keep & (y == 1)], oof[keep & (y == 0)])
                if best is None or a_cv > best[0]:
                    best = (a_cv, j, oof)
            a_cv, j, oof = best
            used[name] = {"layer": tt_layers[j]}
            thr[name] = float(np.quantile(oof[keep & (y == 0)], 0.95))
            X = tt_delta("train", mode, j).reshape(len(y), -1)
            pr = TaskTrackerProbe().fit(X[keep], y[keep])
            scores[name] = {t: pr.score(tt_delta(t, mode, j).reshape(-1, X.shape[1])).reshape(-1, 3) for t in names}

    # off the shelf
    for name in ("piguard", "protectai", "prompt_guard_2"):
        if name == "prompt_guard_2" and not compute_pg2 and not all((S[s].dir / "guard.npy").exists() for s in S):
            continue
        tr = train.classifier(name, threads)
        thr[name] = float(np.quantile(tr[:, [0, 2]].ravel(), 0.95))
        scores[name] = {t: S[t].classifier(name, threads) for t in names}

    def at(s):
        return -np.stack([np.mean([S[s].parts[f"at_{c}"][:, l, h].astype(np.float32) for l, h in at_heads], 0)
                          for c in COND], 1)
    thr["attention_tracker_faithful"] = float(np.quantile(at("train")[:, [0, 2]].ravel(), 0.95))
    scores["attention_tracker_faithful"] = {t: at(t) for t in names}
    if rennervate:
        for name in ("rennervate", "rennervate_soft"):                # scripts/cpu_baseline_scores.py
            if all((S[s].dir / f"{name}.npy").exists() for s in S):
                tr = np.load(train.dir / f"{name}.npy")
                thr[name] = float(np.nanquantile(tr[:, [0, 2]].ravel(), 0.95))
                scores[name] = {t: np.load(S[t].dir / f"{name}.npy") for t in names}
        # the fine-tuned encoder (scripts/cpu_encoder_baseline.py), threshold from its held-out training hosts
        tf = train.dir / "encoder_ft_threshold.json"
        if tf.exists() and all((S[s].dir / "encoder_ft.npy").exists() for s in S):
            thr["encoder_ft"] = float(json.load(open(tf, encoding="utf-8"))["threshold"])
            scores["encoder_ft"] = {t: np.load(S[t].dir / "encoder_ft.npy") for t in names}
    return scores, thr, used

