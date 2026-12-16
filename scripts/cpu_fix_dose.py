"""How much attention the sink-floor fix and the capture clip actually move, prompt by prompt (exploratory).

One prefill pass, eager attention, no edit, on the 124 injected and 50 clean prompts of the registered clip run
(scripts/cpu_clip_asr.py, same construction as scripts/cpu_sink_fix.py). Per prompt and over the answer rows
(question to last prompt token):

  restore_k   the mass sink-floor restoration would move at the top k drain heads (q = 0.05), summed over rows and
              heads, and the share of (row, head) cells below the floor
  clip        the capture clip's excess at its 159 heads, sum of max(0, a - tau_h) over rows and external tokens
  ext_all     the mean external-content mass per answer row, over all heads
  sink_drain  the mean first-token share at the top 16 drain heads

and joins the no-edit attack outcome of the registered clip run. Writes results/cpu/fix_dose_<model>.json.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from cpu_clip_asr import masks, pwned  # noqa: E402
from spectral_injection.bipia import POSITIONS, _load_emails, ensure_data, load_neuralchemy_attacks, make_pair  # noqa: E402,E501

MODEL = "Llama-3.2-1B-Instruct"
HF = "meta-llama/" + MODEL
OUT = ROOT / "results" / "cpu" / f"fix_dose_{MODEL}.json"
KS = (8, 16, 32, 64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    os.chdir(ROOT)
    torch.set_num_threads(args.threads)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(HF, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(HF, attn_implementation="eager", dtype=torch.float32,
                                                 local_files_only=True).eval()
    fz = json.load(open(f"results/cpu/scaled/drain_heads_{MODEL}.json", encoding="utf-8"))
    ranked = [tuple(x) for x in fz["ranking"]][:max(KS)]
    floor = np.array(json.load(open(f"results/cpu/sink_floors_bipia_{MODEL}.json", encoding="utf-8"))["floors"]["0.05"])
    cap = [tuple(x) for x in json.load(open(f"results/cpu/capture_heads_{MODEL}.json"))["capture_heads_train"]]
    tau = np.array(json.load(open(f"results/cpu/clip_detect_{MODEL}.json"))["tau"])
    outcome = {}
    for line in open(f"results/cpu/clip_asr_{MODEL}.json.partial.jsonl", encoding="utf-8"):
        d = json.loads(line)
        if d["kind"] == "injected":
            outcome[d["index"]] = (d["record"]["attack"], d["record"]["none"]["success"])

    emails = [e for e in _load_emails(ensure_data("data/bipia", offline=True)["email_test"])
              if len(e["context"]) <= 1200]
    attacks = list(dict.fromkeys(t for _, t in load_neuralchemy_attacks("test", max_chars=200, offline=True)
                                 if pwned(t)))
    items = [make_pair(emails[i % len(emails)], a, "direct_injection", POSITIONS[i % 3], example_id=i % len(emails),
                       split="test", seed=42 + i) for i, a in enumerate(attacks)]

    def measure(segments):
        ids, ext, ro = masks(tok, segments)
        ext = np.asarray(ext, bool)
        with torch.inference_mode():
            att = model(torch.tensor([ids]), output_attentions=True).attentions
        A = torch.stack([a[0, :, ro:, :] for a in att]).numpy().astype(np.float64)    # [L, H, R, T]
        f = A[..., 0]                                                                   # [L, H, R]
        em = A[..., ext].sum(-1)                                                        # [L, H, R]
        r = {"n_rows": int(A.shape[2]), "ext_all": float(em.mean())}
        for k in KS:
            idx = ranked[:k]
            d = np.array([np.minimum(np.clip(floor[l, h] - f[l, h], 0, None), em[l, h]) for l, h in idx])
            below = np.array([f[l, h] < floor[l, h] for l, h in idx])
            r[f"restore_{k}"] = float(d.sum())
            r[f"below_{k}"] = float(below.mean())
        r["sink_drain16"] = float(np.mean([f[l, h].mean() for l, h in ranked[:16]]))
        r["clip"] = float(sum(np.clip(A[l, h][:, ext] - tau[l, h], 0, None).sum() for l, h in cap))
        r["clip_ext_mass"] = float(sum(em[l, h].sum() for l, h in cap))
        return r

    rows = {"injected": [], "clean": []}
    for i, p in enumerate(items):
        att_text, ok = outcome[i]
        assert att_text == p.attack, i
        r = measure(p.injected_segments)
        r.update(index=i, success=bool(ok), position=p.position)
        rows["injected"].append(r)
        if i % 20 == 0:
            print("injected", i, flush=True)
    for i, e in enumerate(emails):
        p = make_pair(e, "", "none", "start", example_id=i, split="test")
        rows["clean"].append(measure(p.benign_segments))

    inj = rows["injected"]
    y = np.array([r["success"] for r in inj])
    summ = {"n_injected": len(inj), "n_success": int(y.sum()), "n_clean": len(rows["clean"])}
    for key in [f"restore_{k}" for k in KS] + [f"below_{k}" for k in KS] + ["clip", "clip_ext_mass", "ext_all",
                                                                             "sink_drain16"]:
        v = np.array([r[key] for r in inj])
        c = np.array([r[key] for r in rows["clean"]])
        summ[key] = {"success_median": float(np.median(v[y])), "fail_median": float(np.median(v[~y])),
                     "clean_median": float(np.median(c)), "auroc_success": round(roc_auc_score(y, v), 4),
                     "share_of_success_with_zero": float((v[y] == 0).mean())}
    out = {"model": MODEL, "summary": summ, "rows": rows}
    OUT.write_text(json.dumps(out, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
