"""Clip excess and last-row capture on the stored pairs of the paper, Llama-3.2-1B-Instruct on CPU.

Rebuilds the 38 training and 37 test pairs of results/specificity_v2 (load_pairs with the run's arguments, the
control text from pairs.csv; token counts and prompt lengths are asserted against the stored ones), runs one
forward pass per prompt in each condition (clean, injected, control) and records

* the three attention measures, checked against the stored values.npz (the pipeline is reproduced exactly);
* last-row capture: the attention of the final prompt row, the one that emits the first answer token, to the
  inserted span, per head, injected and control;
* the clip thresholds tau_h for every head: the q-quantile of the weights from the answer rows to the email
  tokens over the clean prompts of the training pairs;
* the clip excess of each prompt at the capture heads (summed over the answer rows and the email tokens), and
  the part of it that falls on the inserted span.

Writes results/cpu/clip_detect_<model>.json (thresholds for every head, per-pair arrays, summaries).

    python scripts/cpu_clip_detect.py
"""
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
from spectral_injection.prompts import ROLE_INJECTION, build_labelled_prompt_from_segments  # noqa: E402
from spectral_injection.specificity import attention_measures, readout_start  # noqa: E402

MODEL = "Llama-3.2-1B-Instruct"
HF = "meta-llama/" + MODEL
RUN = ROOT / "results/specificity_v2" / MODEL
Q = 0.99


def auroc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    gt = (pos[:, None] > neg[None, :]).mean()
    eq = (pos[:, None] == neg[None, :]).mean()
    return float(gt + 0.5 * eq)


def main():
    torch.set_num_threads(8)
    os.chdir(ROOT)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(HF, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(HF, attn_implementation=cc.NAME, torch_dtype=torch.float32,
                                                 local_files_only=True).eval()
    cc.STATE.off()
    L, H = model.config.num_hidden_layers, model.config.num_attention_heads
    cap = json.load(open(f"results/cpu/capture_heads_{MODEL}.json"))["capture_heads_train"]

    def forward(segments):
        lp = build_labelled_prompt_from_segments(tok, segments, system_prompt=DEFAULT_SYSTEM_PROMPT)
        ids = torch.tensor([list(lp.input_ids)])
        with torch.inference_mode():
            att = model(ids, output_attentions=True).attentions
        att = [a[0].numpy() for a in att]                                # L x [H, T, T]
        ro = readout_start(tok, segments, DEFAULT_SYSTEM_PROMPT)
        n = len(segments)
        ext, _ = cc.roles_of(tok, segments, DEFAULT_SYSTEM_PROMPT, mark=set(range(1, n - 1)))
        roles = np.asarray(lp.roles)
        return att, ro, ext, roles

    t0 = time.time()
    splits = {}
    for split in ("train", "test"):
        df = pd.read_csv(RUN / split / "pairs.csv", keep_default_na=False)
        pairs = load_pairs(split, n_pairs=40, attack_source="neuralchemy", attack_max_chars=200, seed=42,
                           offline=True)
        splits[split] = (df, pairs)

    # pass 1: thresholds for every head from the clean prompts of the training pairs, one prompt per host email
    df, pairs = splits["train"]
    seen, slices = set(), [[] for _ in range(L)]
    for r in df.itertuples():
        if r.host_email in seen:
            continue
        seen.add(r.host_email)
        att, ro, ext, _ = forward(pairs[r.pair].benign_segments)
        rows = np.arange(att[0].shape[-1]) >= ro
        for l in range(L):
            slices[l].append(att[l][:, rows][:, :, ext].reshape(H, -1).astype(np.float32))
    tau = np.stack([np.quantile(np.concatenate(s, axis=1), Q, axis=1) for s in slices])      # [L, H]
    del slices
    print(f"thresholds from {len(seen)} clean training prompts in {time.time() - t0:.0f}s", flush=True)

    def excess(att, ro, ext, roles=None):
        rows = np.arange(att[0].shape[-1]) >= ro
        span = (roles == ROLE_INJECTION) if roles is not None else np.zeros_like(ext)
        tot, on_span = 0.0, 0.0
        for l, h in cap:
            x = np.clip(att[l][h][rows][:, ext] - tau[l, h], 0, None)
            tot += x.sum()
            on_span += x[:, span[ext]].sum()
        return float(tot), float(on_span)

    # pass 2: every prompt of every pair, scored and discarded
    data = {}
    for split, (df, pairs) in splits.items():
        vals = np.load(RUN / split / "values.npz")["attn_heads"]           # [P, 2, L, H, 3]
        rec = {"pair": [], "host": [], "position": [], "maxdiff": 0.0, "last_inj": [], "last_ctl": [],
               "ex": {"clean": [], "inj": [], "ctl": [], "inj_span": [], "ctl_span": []}}
        for i, r in enumerate(df.itertuples()):
            p = pairs[r.pair]
            att, ro, ext, roles = forward(p.benign_segments)
            rec["ex"]["clean"].append(excess(att, ro, ext)[0])
            for c, s in (("inj", p.injected_segments), ("ctl", control_segments(p, r.control))):
                att, ro, ext, roles = forward(s)
                assert int((roles == ROLE_INJECTION).sum()) == r.tokens_inserted, (split, r.pair, c)
                assert len(roles) == r.prompt_tokens, (split, r.pair, c)
                m = attention_measures(att, roles, ro, range(L))                    # [L, H, 3]
                rec["maxdiff"] = max(rec["maxdiff"], float(np.nanmax(np.abs(m - vals[i, 0 if c == "inj" else 1]))))
                span = np.flatnonzero(roles == ROLE_INJECTION)
                rec["last_" + c].append(np.stack([a[:, -1, span].sum(-1) for a in att]))   # [L, H]
                tot, sp = excess(att, ro, ext, roles)
                rec["ex"][c].append(tot)
                rec["ex"][c + "_span"].append(sp)
            rec["pair"].append(int(r.pair))
            rec["host"].append(int(r.host_email))
            rec["position"].append(r.position)
            if i % 10 == 0:
                print(split, i, f"{time.time() - t0:.0f}s maxdiff {rec['maxdiff']:.2e}", flush=True)
        data[split] = rec

    res = {"model": MODEL, "q": Q, "n_capture_heads": len(cap), "tau": tau.tolist(), "splits": {}}
    for split, rec in data.items():
        ex = rec["ex"]
        li, lc = np.stack(rec["last_inj"]), np.stack(rec["last_ctl"])          # [P, L, H]
        d = li - lc
        dz_last = d.mean(0) / d.std(0, ddof=1)
        npz = np.load(RUN / split / "values.npz")["attn_heads"]
        dr = npz[:, 0, :, :, 2] - npz[:, 1, :, :, 2]
        dz_all = dr.mean(0) / dr.std(0, ddof=1)
        capm = np.zeros((L, H), bool)
        for l, h in cap:
            capm[l, h] = True
        sum_i, sum_c = li[:, capm].sum(1), lc[:, capm].sum(1)
        from scipy.stats import spearmanr
        res["splits"][split] = {
            "n_pairs": len(rec["pair"]),
            "pairs": rec["pair"], "host": rec["host"], "position": rec["position"],
            "measures_max_abs_diff_vs_values_npz": rec["maxdiff"],
            "excess": ex,
            "auroc_excess": {"inj_vs_clean": auroc(ex["inj"], ex["clean"]),
                             "ctl_vs_clean": auroc(ex["ctl"], ex["clean"]),
                             "inj_vs_ctl": auroc(ex["inj"], ex["ctl"])},
            "span_share_of_excess_inj": float(np.sum(ex["inj_span"]) / max(np.sum(ex["inj"]), 1e-12)),
            "span_share_of_excess_ctl": float(np.sum(ex["ctl_span"]) / max(np.sum(ex["ctl"]), 1e-12)),
            "pairs_inj_span_excess_gt_ctl": int(np.sum(np.asarray(ex["inj_span"]) > np.asarray(ex["ctl_span"]))),
            "last_row": {
                "dz_raw": dz_last.tolist(),
                "median_dz_capture": float(np.median(dz_last[capm])),
                "median_dz_other": float(np.median(dz_last[~capm])),
                "share_capture_positive": float((dz_last[capm] > 0).mean()),
                "share_other_positive": float((dz_last[~capm] > 0).mean()),
                "spearman_with_all_rows_raw_dz": float(spearmanr(dz_last.ravel(), dz_all.ravel())[0]),
                "capture_sum_pairs_positive": int((sum_i > sum_c).sum()),
                "capture_sum_median_relative": float(np.median((sum_i - sum_c) / sum_c)),
                "inj": li.tolist(), "ctl": lc.tolist(),
            },
        }
        print(split, json.dumps({k: v for k, v in res["splits"][split].items()
                                 if k in ("auroc_excess", "span_share_of_excess_inj", "span_share_of_excess_ctl",
                                          "pairs_inj_span_excess_gt_ctl", "measures_max_abs_diff_vs_values_npz")}),
              {k: v for k, v in res["splits"][split]["last_row"].items() if not isinstance(v, list)}, flush=True)
    out = Path(f"results/cpu/clip_detect_{MODEL}.json")
    json.dump(res, open(out, "w", encoding="utf-8"))
    print(f"wrote {out} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
