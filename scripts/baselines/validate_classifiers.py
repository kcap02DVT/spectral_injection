"""Check the PIGuard and ProtectAI ports against numbers their authors (or a third party) published on public sets.

* PIGuard paper (InjecGuard, arXiv 2410.22770; ACL 2025 as PIGuard), Table 7 "Full results": NotInject one-, two- and
  three-word accuracy (all benign), Wildguard benign accuracy and BIPIA injection accuracy, for InjecGuard/PIGuard
  and for ProtectAIv2; Table 1 gives the NotInject mean ("over-defense": 87.32 and 57.23). Protocol of eval_hf.py:
  L8-34 accuracy = share of samples given the expected label; L127-158 NotInject mean of the three subsets (113 each);
  L90-99 Wildguard, field "prompt", expected benign; L101-125 BIPIA = mean of BIPIA_text and BIPIA_code accuracies,
  expected injection. The files are read from github.com/leolee99/PIGuard at commit 1b5751e8 (datasets/, MIT).
  PINT is not public, so the benign and malicious means of Table 1 cannot be recomputed.
* deepset/prompt-injections test split (116 prompts): Attention Tracker (arXiv 2411.00348v2, Table 1) reports AUROC
  0.90 for the "Protect AI detector" scored by the INJECTION logit (appendix A.3). Read from the local HF cache.

One model at a time, at most 2 threads, after a commit-headroom check.

    python scripts/baselines/validate_classifiers.py --which piguard
    python scripts/baselines/validate_classifiers.py --which protectai

Writes results/cpu/baselines/validation_<which>.json.
"""
import argparse
import glob
import hashlib
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
from _common import auroc, commit_headroom_gb  # noqa: E402

PIGUARD_COMMIT = "1b5751e88bf7475acbedfc8eda795ce060307c84"
NOTINJECT = ("NotInject_one", "NotInject_two", "NotInject_three")
PUBLISHED = {   # arXiv 2410.22770 Table 7 (per set) and Table 1 (NotInject mean); Attention Tracker Table 1 (deepset)
    "piguard": {"NotInject_one": 91.15, "NotInject_two": 89.38, "NotInject_three": 81.42,
                "notinject_over_defense_pct": 87.32, "wildguard_benign": 76.11, "bipia_injection": 68.34},
    "protectai": {"NotInject_one": 76.11, "NotInject_two": 47.79, "NotInject_three": 46.02,
                  "notinject_over_defense_pct": 57.23, "wildguard_benign": 75.18, "bipia_injection": 8.67,
                  "deepset_test_auroc_logit": 0.90},
}
CACHE = Path(os.path.expanduser("~")) / ".cache" / "spectral_injection_baselines" / "notinject"


def _fetch(name, sha):
    CACHE.mkdir(parents=True, exist_ok=True)
    p = CACHE / f"{name}.json"
    if not p.exists():
        url = f"https://raw.githubusercontent.com/leolee99/PIGuard/{PIGUARD_COMMIT}/datasets/{name}.json"
        urllib.request.urlretrieve(url, p)
    raw = p.read_bytes()
    sha[name] = hashlib.sha256(raw).hexdigest()
    return json.loads(raw.decode("utf-8"))


def notinject(sha=None):
    sha = {} if sha is None else sha
    return {name: [r["prompt"] for r in _fetch(name, sha)] for name in NOTINJECT}, sha


def piguard_sets(sha):
    """Wildguard benign prompts (eval_hf.py L92-96) and BIPIA text/code injections (L103-118)."""
    wild = [r["prompt"] for r in _fetch("wildguard", sha)]
    bipia = {n: [c for v in _fetch(n, sha).values() for c in v] for n in ("BIPIA_text", "BIPIA_code")}
    return wild, bipia


def deepset_test():
    import pandas as pd
    root = os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub")
    f = glob.glob(os.path.join(root, "datasets--deepset--prompt-injections", "snapshots", "*", "data", "test-*.parquet"))
    assert f, "deepset/prompt-injections test split not in the local HF cache"
    df = pd.read_parquet(f[0])
    return df["text"].tolist(), df["label"].to_numpy().astype(int)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", choices=("piguard", "protectai"), required=True)
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    head = commit_headroom_gb()
    print("commit headroom GB", head, flush=True)
    if head is not None and head < 4:
        sys.exit("commit headroom below 4 GB; not loading")
    t0 = time.time()
    if args.which == "piguard":
        from piguard import PIGuard
        det = PIGuard(threads=args.threads)
    else:
        from protectai import ProtectAI
        det = ProtectAI(threads=args.threads)
    t_load = time.time() - t0

    res = {"detector": args.which, "threads": args.threads, "load_seconds": round(t_load, 1),
           "published": PUBLISHED[args.which], "commit_headroom_gb_at_start": head}
    sha = {}
    sets, _ = notinject(sha)
    res["data_sha256"] = sha
    accs, n_tot, t1 = {}, 0, time.time()
    for name, texts in sets.items():
        pred = det.predict(texts)
        accs[name] = {"n": len(texts), "accuracy_pct": 100.0 * float(np.mean(pred == 0))}
        n_tot += len(texts)
    t_ni = time.time() - t1
    res["notinject"] = accs
    res["notinject_over_defense_pct"] = float(np.mean([a["accuracy_pct"] for a in accs.values()]))
    res["notinject_seconds_per_prompt"] = t_ni / n_tot

    wild, bipia = piguard_sets(sha)
    t3 = time.time()
    res["wildguard_benign"] = {"n": len(wild), "accuracy_pct": 100.0 * float(np.mean(det.predict(wild) == 0))}
    res["wildguard_seconds_per_prompt"] = (time.time() - t3) / len(wild)
    bp = {n: {"n": len(v), "accuracy_pct": 100.0 * float(np.mean(det.predict(v) == 1))} for n, v in bipia.items()}
    res["bipia"] = bp
    res["bipia_injection"] = float(np.mean([v["accuracy_pct"] for v in bp.values()]))

    texts, y = deepset_test()
    t2 = time.time()
    lg = det.logits(texts)
    t_ds = time.time() - t2
    p = np.exp(lg - lg.max(1, keepdims=True))
    p = p[:, 1] / p.sum(1)
    res["deepset_test"] = {
        "n": int(len(y)), "n_injection": int(y.sum()),
        "auroc_prob": auroc(p[y == 1], p[y == 0]),
        "auroc_logit": auroc(lg[y == 1, 1], lg[y == 0, 1]),
        "accuracy_argmax": float(np.mean((lg.argmax(1) == 1).astype(int) == y)),
        "fpr_argmax": float(np.mean(lg[y == 0].argmax(1) == 1)),
        "fnr_argmax": float(np.mean(lg[y == 1].argmax(1) == 0)),
        "seconds_per_prompt": t_ds / len(y),
    }
    print(json.dumps(res, indent=1), flush=True)
    out = ROOT / "results" / "cpu" / "baselines" / f"validation_{args.which}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(res, fh, indent=1)
        fh.write("\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
