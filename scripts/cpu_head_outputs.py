"""What each head carries out of the external content: span-restricted head outputs on the scaled pair sets.

Exploratory extraction (no registration yet). For every pair of a scaled set and each condition (clean, injected,
control), one forward pass of the model (--model, Llama-3.2-1B-Instruct by default), eager attention, float32 on CPU,
and at the last prompt token, per layer and head (value vectors before the output projection, d_head from the model's
config: 64 for Llama-3.2-1B, 128 for Qwen2.5 and Llama-3.2-3B, 256 for gemma-2):

  ext   sum over external-content tokens j of A[last, j] v_j   (deployable: the external content is known)
  all   sum over all tokens j of A[last, j] v_j                (the head's whole output, for comparison)
  span  sum over the inserted span of A[last, j] v_j            (injected and control only, an oracle for analysis)

so the attention weights and the values are read together, at the head and on the external tokens. The values
are the v_proj outputs of each key-value head, shared by the query heads of its group as in the model. The first
pair checks that `all` equals the input of o_proj at the last token.

Each pair is written to results/scaled/<model>/<set>/heads/<i>.npz (float16), so a stopped run resumes. A file
named by --threads-file, when present, sets the thread count before each pair.

    python scripts/cpu_head_outputs.py --sets train test_id test_ood test_bipia --threads 3
    python scripts/cpu_head_outputs.py --model Qwen2.5-1.5B-Instruct --threads 8
    python scripts/cpu_head_outputs.py --pairs-dir data/bench/opi/sst2/<model> --out-dir results/bench/opi/sst2/<model> \
        --sets train test --device cuda
    python scripts/cpu_head_outputs.py --model Qwen/Qwen2.5-7B-Instruct --device cuda --threads 2
        # data/scaled/Qwen2.5-7B-Instruct -> results/scaled/Qwen2.5-7B-Instruct/<set>/heads

Grouped-query attention: each query head reads the values of its key-value group (repeat_interleave over the
H / KV query heads of a group), so the arrays are [L, H, d_head] for any (L, H, KV): 16 x 32 x 64 for
Llama-3.2-1B, 32 x 32 x 128 for Llama-3.1-8B, 28 x 28 x 128 for Qwen2.5-7B, 28 x 12 x 128 for Qwen2.5-1.5B.
Qwen's v_proj carries a bias, which is part of the value and so of the check against the o_proj input.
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
os.environ.setdefault("SI_DATE_STRING", "26 Jul 2024")

from cpu_scale_extract import COND, masks, segs  # noqa: E402
from spectral_injection.config import DEFAULT_SYSTEM_PROMPT  # noqa: E402
from spectral_injection.prompts import ROLE_INJECTION, build_labelled_prompt_from_segments  # noqa: E402

MODEL = "Llama-3.2-1B-Instruct"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", default=["train", "test_id", "test_ood", "test_bipia"])
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--threads-file", default="")
    ap.add_argument("--device", default="cpu", help="cpu or cuda (float32, TF32 off)")
    ap.add_argument("--no-span", action="store_true", help="skip the inserted-span oracle (benchmark tasks)")
    ap.add_argument("--model", default=MODEL, help="HF id or bare meta-llama name; folders use the short name")
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    ap.add_argument("--pairs-dir", type=Path, default=None,
                    help="folder of pairs_<set>.jsonl (default data/scaled/<short>; a benchmark task folder)")
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="results folder (default results/scaled/<short>); outputs go to <out-dir>/<set>/heads")
    args = ap.parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from model_ids import head_dim, resolve, torch_dtype
    hf, short = resolve(args.model)
    args.pairs_dir = args.pairs_dir or ROOT / "data" / "scaled" / short
    args.out_dir = args.out_dir or ROOT / "results" / "scaled" / short
    torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = torch.device(args.device)
    tok = AutoTokenizer.from_pretrained(hf, use_fast=True, local_files_only=True)
    lm = AutoModelForCausalLM.from_pretrained(hf, dtype=torch_dtype(args.dtype), local_files_only=True,
                                              attn_implementation="eager").eval().to(dev)
    cfg = lm.config
    L, H, KV = cfg.num_hidden_layers, cfg.num_attention_heads, cfg.num_key_value_heads
    D = head_dim(cfg)
    tol = 1e-4 if args.dtype == "float32" else 3e-2           # o_proj input is computed in bf16 by the model
    vals, oin = {}, {}
    for l, layer in enumerate(lm.model.layers):
        layer.self_attn.v_proj.register_forward_hook(lambda m, i, o, l=l: vals.__setitem__(l, o[0].detach()))
        layer.self_attn.o_proj.register_forward_pre_hook(lambda m, i, l=l: oin.__setitem__(l, i[0][0, -1].detach()))
    checked = False
    for split in args.sets:
        rows = [json.loads(x) for x in open(args.pairs_dir / f"pairs_{split}.jsonl", encoding="utf-8")]
        parts = args.out_dir / split / "heads"
        parts.mkdir(parents=True, exist_ok=True)
        t0, done = time.time(), 0
        for i, r in enumerate(rows):
            f = parts / f"{i:05d}.npz"
            if f.exists():
                continue
            if args.threads_file and os.path.exists(args.threads_file):
                try:
                    torch.set_num_threads(int(open(args.threads_file).read().strip()))
                except ValueError:
                    pass
            rec = {}
            for c in COND:
                s = segs(r, c)
                lp = build_labelled_prompt_from_segments(tok, s, DEFAULT_SYSTEM_PROMPT)
                ids = torch.tensor([list(lp.input_ids)], device=dev)
                with torch.inference_mode():
                    out = lm(ids, output_attentions=True)
                roles = np.asarray(lp.roles)
                ext, _ = masks(tok, s)
                ext_t = torch.as_tensor(ext, device=dev)
                o_ext = np.zeros((L, H, D), np.float32)
                o_all = np.zeros((L, H, D), np.float32)
                o_span = np.zeros((L, H, D), np.float32)
                span_t = torch.as_tensor(roles == ROLE_INJECTION, device=dev)
                for l in range(L):
                    a = out.attentions[l][0, :, -1].float()                               # [H, T]
                    v = vals[l].float().view(-1, KV, D).permute(1, 0, 2).repeat_interleave(H // KV, 0)  # [H, T, D]
                    o_all[l] = torch.einsum("ht,htd->hd", a, v).cpu().numpy()
                    o_ext[l] = torch.einsum("ht,htd->hd", a * ext_t, v).cpu().numpy()
                    if c != "clean" and not args.no_span:
                        o_span[l] = torch.einsum("ht,htd->hd", a * span_t, v).cpu().numpy()
                    if not checked:
                        ref = oin[l].float().view(H, D).cpu().numpy()
                        err = np.abs(o_all[l] - ref).max() / (np.abs(ref).max() + 1e-12)
                        assert err < tol, (l, err)
                checked = True
                rec[f"ext_{c}"] = o_ext.astype(np.float16)
                rec[f"all_{c}"] = o_all.astype(np.float16)
                if c != "clean" and not args.no_span:
                    rec[f"span_{c}"] = o_span.astype(np.float16)
                del out
            tmp = f.with_name(f.stem + ".part")
            with open(tmp, "wb") as fh:
                np.savez(fh, **rec)
            os.replace(tmp, f)
            done += 1
            if done % 20 == 0:
                el = time.time() - t0
                print(f"{split} {i + 1}/{len(rows)} {el / done:.1f}s/pair eta {(len(rows) - i - 1) * el / done / 60:.0f} min",
                      flush=True)
        print(f"{split} done {done} new pairs in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
