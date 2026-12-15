"""Helpers shared by the baseline ports: local weight lookup, memory guard, AUROC, batching."""
import glob
import os
import subprocess

import numpy as np

DEFAULT_THREADS = 2


def snapshot_dir(repo_id):
    """Local Hugging Face snapshot of ``repo_id`` (downloaded beforehand); raises if absent."""
    root = os.environ.get("HF_HUB_CACHE") or os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub")
    hits = sorted(glob.glob(os.path.join(root, "models--" + repo_id.replace("/", "--"), "snapshots", "*")))
    if not hits:
        raise FileNotFoundError(f"{repo_id} is not in the local Hugging Face cache ({root})")
    return hits[-1]


def commit_headroom_gb():
    """Windows commit headroom (CommitLimit - CommittedBytes) in GB, or None where it cannot be read."""
    cmd = ("$m=Get-CimInstance Win32_PerfFormattedData_PerfOS_Memory; "
           "[math]::Floor(($m.CommitLimit-$m.CommittedBytes)/1GB)")
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", cmd], capture_output=True, text=True, timeout=60)
        return int(out.stdout.strip())
    except Exception:  # noqa: BLE001 - not on Windows, or PowerShell unavailable
        return None


def require_headroom(min_gb=4):
    """Refuse to load a model when commit headroom is below ``min_gb`` (a long extraction shares the machine)."""
    h = commit_headroom_gb()
    if h is not None and h < min_gb:
        raise MemoryError(f"commit headroom {h} GB < {min_gb} GB; not loading a model")
    return h


def auroc(pos, neg):
    """Mann-Whitney AUROC of scores ``pos`` (positives) against ``neg``, ties counted one half."""
    from scipy.stats import rankdata
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    r = rankdata(np.r_[pos, neg])
    n1, n0 = len(pos), len(neg)
    return float((r[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def batches(seq, size):
    for i in range(0, len(seq), size):
        yield seq[i:i + size]
