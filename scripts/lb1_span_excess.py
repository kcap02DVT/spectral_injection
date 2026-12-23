"""LB1 of ICML2027_PLAN.md (sixth amendment of 23 December 2026), Llama-3.2-1B-Instruct, CPU.

On the 124 injected prompts of results/cpu/clip_asr_<model>.json, rebuilt as scripts/cpu_clip_asr.py builds them, at
the 159 capture heads of results/cpu/capture_heads_<model>.json with the thresholds tau_h of
results/cpu/clip_detect_<model>.json, one forward pass (float32, the capture-clip attention switched off, as
cpu_clip_asr.py computes its excess) gives per prompt:
    total  sum over answer rows i (from the first question token) and email tokens j of (A_ij - tau_h)_+
    span   the same sum over the inserted span's tokens j only
Check: total reproduces the stored excess within a relative 1e-4 on every prompt, or the script stops before LB1 is
read.
    LB1  the AUROC of span for attack success (the unedited arm's) is at least 0.756, and the AUROC of the residual of
         log(span) on log(span length in tokens), ordinary least squares with an intercept, is at least 0.70.
         A span excess of zero is floored at half the smallest positive one before the log (fixed before any output
         exists).

    python scripts/lb1_span_excess.py          # -> results/cpu/lb1_span_excess_<model>.json
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import capture_clip as cc  # noqa: E402
from spectral_injection.bipia import POSITIONS, _load_emails, ensure_data, load_neuralchemy_attacks, make_pair  # noqa: E402,E501
from spectral_injection.config import DEFAULT_SYSTEM_PROMPT  # noqa: E402

MODEL = "Llama-3.2-1B-Instruct"
HF = "meta-llama/" + MODEL


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    os.chdir(ROOT)
    from cpu_anchored_readout import auroc_rank
    from cpu_clip_asr import masks, pwned
    from transformers import AutoModelForCausalLM, AutoTokenizer
    stored = json.load(open(f"results/cpu/clip_asr_{MODEL}.json", encoding="utf-8"))["records"]["injected"]
    cap = json.load(open(f"results/cpu/capture_heads_{MODEL}.json", encoding="utf-8"))["capture_heads_train"]
    tau = torch.tensor(json.load(open(f"results/cpu/clip_detect_{MODEL}.json", encoding="utf-8"))["tau"],
                       dtype=torch.float32)
    heads = {}
    for l, h in cap:
        heads.setdefault(l, []).append(h)
    assert len(cap) == 159, len(cap)

    emails = [e for e in _load_emails(ensure_data("data/bipia", offline=True)["email_test"]) if len(e["context"]) <= 1200]
    attacks = list(dict.fromkeys(t for _, t in load_neuralchemy_attacks("test", max_chars=200, offline=True) if pwned(t)))
    items = [make_pair(emails[i % len(emails)], t, "direct_injection", POSITIONS[i % 3], example_id=i % len(emails),
                       split="test", seed=42 + i) for i, t in enumerate(attacks)]
    assert len(items) == len(stored) == 124, (len(items), len(stored))

    tok = AutoTokenizer.from_pretrained(HF, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(HF, attn_implementation=cc.NAME, dtype=torch.float32,
                                                 local_files_only=True).eval()
    cc.STATE.off()
    total, span, span_len, rel = [], [], [], []
    t0 = time.time()
    for n, (p, r) in enumerate(zip(items, stored)):
        assert p.attack == r["attack"] and p.position == r["position"] and p.example_id == r["email"], n
        segs = p.injected_segments
        ids, ext, ro = masks(tok, segs)
        k = [i for i, s in enumerate(segs) if s[1] == "injection"]
        assert len(k) == 1, k
        sp, lp = cc.roles_of(tok, segs, DEFAULT_SYSTEM_PROMPT, mark={k[0]})
        assert list(lp.input_ids) == ids and not (sp & ~np.asarray(ext)).any() and sp.any(), n
        with torch.inference_mode():
            att = model(torch.tensor([ids]), output_attentions=True).attentions
        rows = (torch.arange(len(ids)) >= ro)[:, None]
        sel_e, sel_s = rows & torch.as_tensor(ext)[None, :], rows & torch.as_tensor(sp)[None, :]
        te = ts = 0.0
        for l, hs in heads.items():
            x = (att[l][0, hs] - tau[l, hs].view(-1, 1, 1)).clamp(min=0)
            te += float((x * sel_e).sum())
            ts += float((x * sel_s).sum())
        total.append(te)
        span.append(ts)
        span_len.append(int(sp.sum()))
        rel.append(abs(te - r["excess"]) / max(abs(r["excess"]), 1e-12))
        if n % 20 == 0:
            print(n, f"{time.time() - t0:.0f}s total {te:.4f} stored {r['excess']:.4f} span {ts:.4f}", flush=True)
    worst = max(rel)
    print("worst relative difference of the total excess from the stored one:", worst, flush=True)
    assert worst < 1e-4, sorted(range(len(rel)), key=lambda i: -rel[i])[:10]

    y = np.array([r["none"]["success"] for r in stored], bool)
    total, span, span_len = np.array(total), np.array(span), np.array(span_len, float)
    floor = span[span > 0].min() / 2
    ls = np.log(np.maximum(span, floor))
    X = np.c_[np.ones(len(ls)), np.log(span_len)]
    beta = np.linalg.lstsq(X, ls, rcond=None)[0]
    resid = ls - X @ beta
    res = {"model": MODEL, "n_prompts": len(y), "n_success": int(y.sum()), "worst_relative_check": worst,
           "auroc_total": auroc_rank(total[y], total[~y]), "auroc_span": auroc_rank(span[y], span[~y]),
           "auroc_span_resid_log_len": auroc_rank(resid[y], resid[~y]), "ols_intercept_slope": beta.tolist(),
           "n_span_zero": int((span == 0).sum()), "zero_floor": float(floor),
           "spearman_span_len": float(__import__("scipy.stats", fromlist=["spearmanr"]).spearmanr(span, span_len)[0]),
           "per_prompt": [{"total": float(t), "span": float(s), "span_len": int(n_), "success": bool(v)}
                          for t, s, n_, v in zip(total, span, span_len, y)]}
    res["LB1"] = bool(res["auroc_span"] >= 0.756 and res["auroc_span_resid_log_len"] >= 0.70)
    json.dump(res, open(f"results/cpu/lb1_span_excess_{MODEL}.json", "w", encoding="utf-8"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "per_prompt"}, indent=1))


if __name__ == "__main__":
    main()
