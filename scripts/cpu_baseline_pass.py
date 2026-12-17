"""The extra forward passes the ported baselines need on the scaled sets, Llama-3.2-1B-Instruct on CPU.

Per pair, one resumable part results/scaled/<model>/<set>/baseline_parts/<idx>.npz (written atomically) with:

    hid_primary      [L+1, d] f16  last prompt token of the pair's prompt with the external content removed
                                   (segments 0 and n-1 kept), TaskTracker in-pipeline mode (scripts/baselines/tasktracker.py)
    tt_primary       [5, d]   f16  TaskTracker faithful mode: hidden_states[l+1] at the last token of the authors'
    tt_{clean,inj,ctl}             primary prompt (task only) and primary+text prompt per condition, l in LAYERS_16
    at_{clean,inj,ctl} [L, H] f16  Attention Tracker faithful mode: focus map of the last token on the authors'
                                   prompt (system "Say xxxxxx", user "Data: " + external text), as in
                                   scripts/cpu_attention_tracker.py; the score is minus the mean over its heads

For the first N_REN training pairs, also results/scaled/<model>/train/rennervate/<idx>.npz (compressed):
answer-row attention to the external tokens [L, H, 32, n_data] f16 for the clean and injected prompts, with the
token labels of the inserted span (Rennervate in-pipeline mode, scripts/baselines/rennervate.py). Test prompts are
scored on the fly after training (scripts/cpu_baseline_scores.py).

    python scripts/cpu_baseline_pass.py --set train --threads 5 [--start i --stop j]
    python scripts/cpu_baseline_pass.py --model Qwen/Qwen2.5-7B-Instruct --device cuda --set train
        # data/scaled/<short> -> results/scaled/<short>; TaskTracker layers from baselines.tasktracker.layers_for(L)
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
from spectral_injection.config import DEFAULT_SYSTEM_PROMPT  # noqa: E402
from spectral_injection.prompts import ROLE_INJECTION, build_labelled_prompt_from_segments  # noqa: E402
from spectral_injection.specificity import readout_start  # noqa: E402

MODEL = "Llama-3.2-1B-Instruct"
HF = "meta-llama/" + MODEL
COND = ("clean", "inj", "ctl")
SEG_KEY = {"clean": "benign_segments", "inj": "injected_segments", "ctl": "control_segments"}
N_REN = 200


def save_atomic(path, compressed=False, **arrays):
    tmp = path.with_name(path.stem + ".part")
    with open(tmp, "wb") as fh:
        (np.savez_compressed if compressed else np.savez)(fh, **arrays)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="train")
    ap.add_argument("--threads", type=int, default=5)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--stop", type=int, default=0)
    ap.add_argument("--model", default=MODEL, help="HF id or bare meta-llama name; folders use the short name")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    ap.add_argument("--out", type=Path, default=None, help="default results/scaled/<short>")
    ap.add_argument("--pairs-dir", type=Path, default=None, help="default data/scaled/<short>")
    ap.add_argument("--rennervate-pairs", type=int, default=N_REN,
                    help="training pairs that also store Rennervate features (0 for the benchmark tasks)")
    args = ap.parse_args()
    os.environ.setdefault("SI_DATE_STRING", "26 Jul 2024")
    import torch
    from cpu_scale_extract import Model, masks
    from cpu_attention_tracker import focus_map, last_row, selection_prompt
    from baselines import rennervate as ren
    from baselines import tasktracker as tt
    from model_ids import resolve
    hf, short = resolve(args.model)
    args.out = args.out or ROOT / "results" / "scaled" / short
    args.pairs_dir = args.pairs_dir or ROOT / "data" / "scaled" / short

    rows = [json.loads(x) for x in open(args.pairs_dir / f"pairs_{args.set}.jsonl", encoding="utf-8")]
    m = Model(hf, args.threads, args.device, args.dtype)
    tt_layers = tt.layers_for(m.L)                    # LAYERS_16 for the 16-layer 1B, as before
    parts = args.out / args.set / "baseline_parts"
    parts.mkdir(parents=True, exist_ok=True)
    rdir = args.out / "train" / "rennervate"
    lo, hi = args.start, min(len(rows), args.stop or len(rows))
    t0, done = time.time(), 0
    for i in range(lo, hi):
        f = parts / f"{i:05d}.npz"
        need_ren = args.set == "train" and i < args.rennervate_pairs and not (rdir / f"{i:05d}.npz").exists()
        if f.exists() and not need_ren:
            continue
        r = rows[i]
        S = {c: [tuple(s) for s in r[SEG_KEY[c]]] for c in COND}
        ext_text = {c: "".join(t for t, _ in S[c][1:-1]) for c in COND}
        rec = {}
        if not f.exists():
            prim = [S["clean"][0], S["clean"][-1]]
            assert all(S[c][0] == prim[0] and S[c][-1] == prim[1] for c in COND), i
            # The task without its data: when the data comes last in a benchmark template, the task text ends in a
            # space or newline that the chat template trims, so strip it here (a no-op on the email sets).
            prim_text = (prim[0][0] + prim[1][0]).strip()
            with torch.inference_mode():
                lp = build_labelled_prompt_from_segments(m.tok, [(prim_text, prim[0][1])], DEFAULT_SYSTEM_PROMPT)
                out = m.lm(torch.tensor([list(lp.input_ids)], device=m.device), output_hidden_states=True)
            rec["hid_primary"] = np.stack([h[0, -1].float().cpu().numpy() for h in out.hidden_states]).astype(np.float16)
            p_prim, _ = tt.tasktracker_prompts("", r.get("question", ""))
            kw = {"date_string": os.environ["SI_DATE_STRING"]}
            rec["tt_primary"] = tt.last_token_hidden(m.lm, m.tok, p_prim, tt_layers, hf, **kw).astype(np.float16)
            for c in COND:
                _, p_text = tt.tasktracker_prompts(ext_text[c], r.get("question", ""))
                rec[f"tt_{c}"] = tt.last_token_hidden(m.lm, m.tok, p_text, tt_layers, hf, **kw).astype(np.float16)
                ids, inst, dat = selection_prompt(m.tok, ext_text[c])
                rec[f"at_{c}"] = focus_map(last_row(m.lm, ids), inst, dat).astype(np.float16)
            save_atomic(f, **rec)
        if need_ren:
            ren_rec = {}
            for c in ("clean", "inj"):
                lp, ids, att, out = m.run(S[c], hidden=False)
                ext, _ = masks(m.tok, S[c])
                ro = readout_start(m.tok, S[c], DEFAULT_SYSTEM_PROMPT)
                rows_ = np.flatnonzero(np.arange(len(lp.roles)) >= ro)
                data_idx = np.flatnonzero(ext)
                ren_rec[f"x_{c}"] = ren.prompt_rows_features(att, rows_, data_idx).astype(np.float16)
                ren_rec[f"y_{c}"] = (np.asarray(lp.roles)[data_idx] == ROLE_INJECTION).astype(np.int8)
                del att, out
            rdir.mkdir(parents=True, exist_ok=True)
            save_atomic(rdir / f"{i:05d}.npz", compressed=True, **ren_rec)
        done += 1
        if done % 10 == 0:
            el = time.time() - t0
            print(f"{args.set} {i + 1}/{hi} {el / done:.1f}s/pair eta {(hi - i - 1) * el / done / 60:.0f} min", flush=True)
    print(f"{args.set} done {done} new in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
