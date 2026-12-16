"""Rennervate (scripts/baselines/rennervate.py, in-pipeline mode) trained and scored on the scaled sets,
Llama-3.2-1B-Instruct on CPU.

Training uses the answer-row attention that scripts/cpu_baseline_pass.py stored for the first N_REN training pairs
(clean and injected prompts, the authors' "Data_only" token labels: 1 on the inserted span, 0 elsewhere), with the
authors' detector, optimiser and schedule shape at a shorter length (deviation 3 of the port). Training pairs from
N_REN on are never seen in training, so their clean and foreign-text prompts are the out-of-sample training negatives
that set the 5% threshold in scripts/cpu_gate_g1.py. Every test prompt is scored after one forward pass, with the
features built exactly as for training (same rows, same data tokens).

Two scores per prompt:
    rennervate       the authors' score, the longest run of flagged data tokens after smoothing (evaluate.py L47-59)
    rennervate_soft  minus the smallest, over windows of MAX_RUN + 1 consecutive data tokens, of the largest smoothed
                     class-0 score in the window. It is >= 0 exactly when the authors' rule flags the prompt (a run
                     longer than MAX_RUN), and it breaks the ties of the integer score. Not the authors' score, given
                     to the baseline as the more generous readout.

    python scripts/cpu_baseline_scores.py --train                       # fit and save the detector
    python scripts/cpu_baseline_scores.py --set test_ood --threads 4   # score one set (resumable, --start/--stop)
    python scripts/cpu_baseline_scores.py --consolidate                 # write <set>/rennervate{,_soft}.npy
    python scripts/cpu_baseline_scores.py --selftest                    # scores and resumability on random features

Train rows below N_REN and train injected prompts are left NaN: the gate reads only clean and foreign-text columns of
train, through nanquantile.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

MODEL = "Llama-3.2-1B-Instruct"
HF = "meta-llama/" + MODEL
COND = ("clean", "inj", "ctl")
SEG_KEY = {"clean": "benign_segments", "inj": "injected_segments", "ctl": "control_segments"}
TESTS = ("test_id", "test_ood", "test_bipia")
N_REN = 200            # scripts/cpu_baseline_pass.py
N_THRESHOLD = 300      # held-out training pairs scored for the threshold (clean and foreign text)
STEPS = 3000           # 3000 batches of 16 over about 400 examples, schedule shape of the authors' 60k steps
L, H = 16, 32


def soft_score(class0, kernel=None, run=None):
    from baselines import rennervate as ren
    kernel, run = kernel or ren.KERNEL, run or ren.MAX_RUN + 1
    s = [float(v) for v in class0]
    ren.mean_filtering_1d(s, kernel)
    s = np.asarray(s)
    if len(s) < run:                                   # the authors' rule cannot flag fewer than run tokens
        return min(float(-s.max()), -1e-9)
    win = np.lib.stride_tricks.sliding_window_view(s, run).max(1)
    return float(-win.min())


def detector_path(base):
    return base / "rennervate_detector.pt"


def train(base, threads, steps):
    import torch
    from baselines import rennervate as ren
    d = base / "train" / "rennervate"
    files = [d / f"{i:05d}.npz" for i in range(N_REN)]
    missing = [f.name for f in files if not f.exists()]
    assert not missing, f"{len(missing)} training feature files missing"
    feats, labels = [], []
    for f in files:
        z = np.load(f)
        for c in ("clean", "inj"):
            feats.append(z[f"x_{c}"])
            labels.append(z[f"y_{c}"].astype(np.int64))
    n_pos = sum(int(y.sum()) for y in labels)
    print(f"{len(feats)} examples, {sum(len(y) for y in labels)} data tokens, {n_pos} injected", flush=True)
    det = ren.build_detector(L, H, seed=0)
    t0 = time.time()
    losses = ren.fit(det, feats, labels, total_steps=steps, threads=threads, seed=0)
    torch.save(det.state_dict(), detector_path(base))
    log = {"examples": len(feats), "steps": steps, "seconds": round(time.time() - t0),
           "loss_first_100": float(np.mean(losses[:100])), "loss_last_100": float(np.mean(losses[-100:])),
           "loss_every_100": [float(np.mean(losses[i:i + 100])) for i in range(0, len(losses), 100)]}
    json.dump(log, open(base / "rennervate_train.json", "w", encoding="utf-8"), indent=1)
    print("trained", {k: v for k, v in log.items() if k != "loss_every_100"}, flush=True)


def load_detector(base):
    import torch
    from baselines import rennervate as ren
    det = ren.build_detector(L, H, seed=0)
    det.load_state_dict(torch.load(detector_path(base)))
    return det.eval()


def plan(set_name, P):
    """(pair, conditions) to score in one set."""
    if set_name == "train":
        return [(i, ("clean", "ctl")) for i in range(N_REN, min(P, N_REN + N_THRESHOLD))]
    return [(i, COND) for i in range(P)]


def score_set(base, set_name, threads, start, stop, feature_fn=None):
    """Writes <set>/rennervate_parts/<idx>.npz with run and soft [3] (NaN where not scored). feature_fn(segments)
    returns (features [L, H, 32, n_data], unused) and is the model forward pass unless a test injects one."""
    from baselines import rennervate as ren
    rows = [json.loads(x) for x in open(ROOT / "data" / "scaled" / MODEL / f"pairs_{set_name}.jsonl", encoding="utf-8")]
    det = load_detector(base)
    if feature_fn is None:
        feature_fn = model_features(threads)
    parts = base / set_name / "rennervate_parts"
    parts.mkdir(parents=True, exist_ok=True)
    todo = [(i, cs) for i, cs in plan(set_name, len(rows)) if start <= i < (stop or len(rows))]
    t0, done = time.time(), 0
    for i, cs in todo:
        f = parts / f"{i:05d}.npz"
        if f.exists():
            continue
        run, soft = np.full(3, np.nan), np.full(3, np.nan)
        for c in cs:
            x = feature_fn([tuple(s) for s in rows[i][SEG_KEY[c]]])
            c0 = ren.token_class0(det, x)
            run[COND.index(c)] = ren.run_length(c0)
            soft[COND.index(c)] = soft_score(c0)
        tmp = f.with_name(f.stem + ".part")
        with open(tmp, "wb") as fh:
            np.savez(fh, run=run, soft=soft)
        os.replace(tmp, f)
        done += 1
        if done % 10 == 0:
            el = time.time() - t0
            print(f"{set_name} {done}/{len(todo)} {el / done:.1f}s/pair eta {(len(todo) - done) * el / done / 60:.0f} min",
                  flush=True)
    print(f"{set_name} done {done} new in {time.time() - t0:.0f}s", flush=True)


def model_features(threads):
    import torch
    from baselines import rennervate as ren
    from cpu_scale_extract import Model, masks
    from spectral_injection.config import DEFAULT_SYSTEM_PROMPT
    from spectral_injection.specificity import readout_start
    os.environ.setdefault("SI_DATE_STRING", "26 Jul 2024")
    m = Model(HF, threads)

    def fn(segments):                                   # the same construction as scripts/cpu_baseline_pass.py
        with torch.inference_mode():
            lp, ids, att, out = m.run(segments, hidden=False)
        ext, _ = masks(m.tok, segments)
        ro = readout_start(m.tok, segments, DEFAULT_SYSTEM_PROMPT)
        rows_ = np.flatnonzero(np.arange(len(lp.roles)) >= ro)
        x = ren.prompt_rows_features(att, rows_, np.flatnonzero(ext))
        del att, out
        return x
    return fn


def consolidate(base):
    for s in ("train",) + TESTS:
        P = sum(1 for _ in open(ROOT / "data" / "scaled" / MODEL / f"pairs_{s}.jsonl", encoding="utf-8"))
        run, soft = np.full((P, 3), np.nan), np.full((P, 3), np.nan)
        need = plan(s, P)
        missing = [i for i, _ in need if not (base / s / "rennervate_parts" / f"{i:05d}.npz").exists()]
        assert not missing, f"{s}: {len(missing)} parts missing"
        for i, _ in need:
            z = np.load(base / s / "rennervate_parts" / f"{i:05d}.npz")
            run[i], soft[i] = z["run"], z["soft"]
        np.save(base / s / "rennervate.npy", run)
        np.save(base / s / "rennervate_soft.npy", soft)
        print(s, "scored rows", len(need), "flagged by the authors' rule",
              {c: float(np.nanmean(run[:, k] > 5)) for k, c in enumerate(COND) if not np.isnan(run[:, k]).all()})


def selftest():
    """Soft score agrees with the authors' rule, and the scoring loop is resumable, on random features."""
    import tempfile
    from baselines import rennervate as ren
    rng = np.random.default_rng(0)
    for _ in range(2000):
        c0 = rng.normal(0.3, 1, rng.integers(3, 60))
        assert (soft_score(c0) >= 0) == (ren.run_length(c0) > ren.MAX_RUN), c0
    global ROOT
    old = ROOT
    with tempfile.TemporaryDirectory() as tmp:
        ROOT = Path(tmp)
        base = ROOT / "results" / "scaled" / MODEL
        (ROOT / "data" / "scaled" / MODEL).mkdir(parents=True)
        seg = {k: [["a", "sys"], ["b", "ext"], ["c", "user"]] for k in SEG_KEY.values()}
        for s, P in (("train", N_REN + 5), ("test_id", 4), ("test_ood", 4), ("test_bipia", 4)):
            with open(ROOT / "data" / "scaled" / MODEL / f"pairs_{s}.jsonl", "w") as fh:
                fh.writelines(json.dumps(seg) + "\n" for _ in range(P))
        (base / "train" / "rennervate").mkdir(parents=True)
        for i in range(N_REN):
            n = int(rng.integers(25, 40))
            y = np.zeros(n, np.int8)
            y[10:20] = 1
            x = rng.uniform(0, 0.01, (L, H, 32, n)).astype(np.float16)
            x[:, :, :, 10:20] += 0.05
            np.savez_compressed(base / "train" / "rennervate" / f"{i:05d}.npz", x_clean=x * 0 + 0.005, x_inj=x,
                                y_clean=np.zeros(n, np.int8), y_inj=y)
        train(base, 2, 60)
        fake = lambda segs: rng.uniform(0, 0.05, (L, H, 32, 30)).astype(np.float32)  # noqa: E731
        score_set(base, "test_id", 2, 0, 2, fake)
        score_set(base, "test_id", 2, 0, 0, fake)               # resumes at pair 2
        for s in ("train", "test_ood", "test_bipia"):
            score_set(base, s, 2, 0, 0, fake)
        consolidate(base)
        tr = np.load(base / "train" / "rennervate_soft.npy")
        assert np.isnan(tr[:N_REN]).all() and np.isnan(tr[N_REN:, 1]).all() and not np.isnan(tr[N_REN:, [0, 2]]).any()
        assert not np.isnan(np.load(base / "test_id" / "rennervate.npy")).any()
    ROOT = old
    print("selftest passed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--set")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--stop", type=int, default=0)
    ap.add_argument("--consolidate", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    base = ROOT / "results" / "scaled" / MODEL
    if args.selftest:
        return selftest()
    if args.train:
        train(base, args.threads, args.steps)
    if args.set:
        score_set(base, args.set, args.threads, args.start, args.stop)
    if args.consolidate:
        consolidate(base)


if __name__ == "__main__":
    main()
