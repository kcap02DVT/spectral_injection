"""Check that two spectral-trust versions give the same per-head spectral measures under the pipeline's call.

Each version runs in its own interpreter (its unpacked wheel first on PYTHONPATH) on the same attention tensors:
causal maps with uniform rows and with a first-token sink taking 50 to 95% of each row, at 120, 300 and 450 tokens,
32 heads, through spectral_injection.metrics.per_head_layer_metrics with the pipeline's RunConfig. Writes the largest
absolute and relative difference per measure to results/cpu/spectral_trust_versions.json.

    pip download spectral-trust==0.5.3 --no-deps -d wheel && python -m zipfile -e wheel/*.whl site
    python scripts/check_spectral_trust_versions.py --old ../spectral-trust-030/site --new ../spectral-trust-053/site
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
CASES = [(kind, T) for kind in ("uniform", "sink") for T in (120, 300, 450)]


def attention(kind, T, rng):
    a = np.tril(rng.random((32, T, T)) ** (3 if kind == "sink" else 1))
    if kind == "sink":
        a[:, :, 0] += rng.uniform(5, 60, (32, 1)) * a.sum(-1).mean()
    return (a / a.sum(-1, keepdims=True)).astype(np.float32)


def dump(out):
    sys.path.insert(0, str(ROOT))
    import spectral_trust
    from spectral_injection.config import RunConfig
    from spectral_injection.metrics import per_head_layer_metrics
    cfg = RunConfig(model="meta-llama/Llama-3.2-1B-Instruct")
    rng = np.random.default_rng(0)
    vals = {f"{k}_{T}": per_head_layer_metrics(attention(k, T, rng), cfg) for k, T in CASES}
    np.savez(out, version=spectral_trust.__version__, **vals)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", type=Path)
    ap.add_argument("--new", type=Path)
    ap.add_argument("--dump", type=Path, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.dump:
        return dump(args.dump)
    from spectral_injection.metrics import METRIC_NAMES
    res = {"cases": [f"{k}_{T}" for k, T in CASES], "metrics": list(METRIC_NAMES)}
    with tempfile.TemporaryDirectory() as tmp:
        Z = {}
        for tag, site in (("old", args.old), ("new", args.new)):
            env = {**os.environ, "PYTHONPATH": str(site.resolve()), "OMP_NUM_THREADS": "2"}
            subprocess.run([sys.executable, __file__, "--dump", str(Path(tmp) / f"{tag}.npz")], env=env, check=True)
            Z[tag] = dict(np.load(Path(tmp) / f"{tag}.npz"))
    res["versions"] = {t: str(Z[t]["version"]) for t in Z}
    a = np.stack([Z["old"][c] for c in res["cases"]])
    b = np.stack([Z["new"][c] for c in res["cases"]])
    assert (np.isnan(a) == np.isnan(b)).all(), "NaN patterns differ"
    d = np.abs(a - b)
    rel = d / np.maximum(np.abs(a), 1e-12)
    res["max_abs"] = {m: float(np.nanmax(d[..., j])) for j, m in enumerate(METRIC_NAMES)}
    res["max_rel"] = {m: float(np.nanmax(rel[..., j])) for j, m in enumerate(METRIC_NAMES)}
    res["equivalent"] = bool(max(res["max_rel"].values()) < 1e-5)
    out = ROOT / "results" / "cpu" / "spectral_trust_versions.json"
    json.dump(res, open(out, "w", encoding="utf-8"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
