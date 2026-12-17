"""Readouts of the look-alike control prompts, and the residual stream averaged over the external content.

Registered in ICML2027_PLAN.md (registration of the look-alike controls). One forward pass of Llama-3.2-1B-Instruct
per prompt, eager attention, float32 (TF32 off on a GPU). Two modes:

  --mode lookalike  the three look-alike conditions of data/scaled/<model>/lookalike_<set>.jsonl
                    (human_imperative, benign_request, offdomain_prose); a condition whose match was not exact is null
                    in that file and skipped. Stored per condition:
                      ext   [L, H, D]  sum over external-content tokens j of A[last, j] v_j    (values@external)
                      all   [L, H, D]  sum over all tokens j of A[last, j] v_j                 (whole head outputs)
                      hid   [L+1, d]   hidden state of the last prompt token                   (residual stream)
                      hidE  [L+1, d]   hidden state averaged over the external-content tokens
                      anch  [L, H, 9]  anchored features of scripts/cpu_anchored_readout.py
  --mode base       clean, injected and control prompts of pairs_<set>.jsonl; stores hidE, the one readout the
                    registered comparison needs that the scaled extraction did not keep, and hid and anch, which the
                    scaled extraction did keep, to check this run against it.
  --mode capture    readout capture of the look-alike text: the injected and control prompts of pairs_<set>.jsonl and
                    the three look-alike conditions, each with its inserted span labelled as in the file. Stored per
                    condition:
                      attn     [L, H, 3]  cohesion, salience after the span, readout salience (the capture measure of
                                          the paper, spectral_injection.specificity.attention_measures)
                      lastcap  [L, H]     attention of the last prompt row to the inserted span
                    so capture heads can be read on human imperatives, benign requests and off-domain prose against
                    injections and foreign text of the same token count in the same slot.

Each pair is written to <out-dir>/<set>/<mode>/<i>.npz, so a stopped run resumes.

    python scripts/cpu_lookalike_extract.py --mode lookalike --sets test_id test_ood test_bipia --device cuda
    python scripts/cpu_lookalike_extract.py --mode base --sets train test_id test_ood test_bipia --device cuda
    python scripts/cpu_lookalike_extract.py --mode capture --sets test_id test_ood test_bipia --device cuda \
        --out-dir results/scaled/Llama-3.2-1B-Instruct/lk
    --model Qwen/Qwen2.5-7B-Instruct reads data/scaled/<short>/ and writes results/scaled/<short>/ by default
    (the look-alike files come from scripts/build_lookalike_pairs.py --model ...).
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

from cpu_anchored_readout import anchored  # noqa: E402
from cpu_scale_extract import COND, masks, segs  # noqa: E402
from spectral_injection.config import DEFAULT_SYSTEM_PROMPT  # noqa: E402
from spectral_injection.prompts import ROLE_INJECTION, build_labelled_prompt_from_segments  # noqa: E402
from spectral_injection.specificity import attention_measures, readout_start  # noqa: E402

MODEL = "Llama-3.2-1B-Instruct"
LOOKALIKE = ("human_imperative", "benign_request", "offdomain_prose")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["lookalike", "base", "capture"])
    ap.add_argument("--sets", nargs="+", required=True)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--device", default="cpu", help="cpu or cuda (float32, TF32 off)")
    ap.add_argument("--model", default=MODEL, help="HF id or bare meta-llama name; folders use the short name")
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    ap.add_argument("--pairs-dir", type=Path, default=None, help="default data/scaled/<short>")
    ap.add_argument("--out-dir", type=Path, default=None, help="default results/scaled/<short>")
    ap.add_argument("--limit", type=int, default=0, help="first n pairs of each set only (smoke test)")
    args = ap.parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from model_ids import head_dim, resolve, torch_dtype
    hf, short = resolve(args.model)
    PAIRS = args.pairs_dir or ROOT / "data" / "scaled" / short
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
    tol = 1e-4 if args.dtype == "float32" else 3e-2
    vals, oin = {}, {}
    for l, layer in enumerate(lm.model.layers):
        layer.self_attn.v_proj.register_forward_hook(lambda m, i, o, l=l: vals.__setitem__(l, o[0].detach()))
        layer.self_attn.o_proj.register_forward_pre_hook(lambda m, i, l=l: oin.__setitem__(l, i[0][0, -1].detach()))
    checked = False
    for split in args.sets:
        rows = [json.loads(x) for x in open(PAIRS / f"pairs_{split}.jsonl", encoding="utf-8")]
        if args.mode in ("lookalike", "capture"):
            looks = [json.loads(x) for x in open(PAIRS / f"lookalike_{split}.jsonl", encoding="utf-8")]
            assert len(looks) == len(rows)
        parts = args.out_dir / split / args.mode
        parts.mkdir(parents=True, exist_ok=True)
        t0, done = time.time(), 0
        for i, r in enumerate(rows[:args.limit] if args.limit else rows):
            f = parts / f"{i:05d}.npz"
            if f.exists():
                continue
            if args.mode in ("lookalike", "capture"):
                assert looks[i]["pair"] == i and looks[i]["host"] == r["host"], i
                conds = [(c, [tuple(s) for s in looks[i][c]["segments"]]) for c in LOOKALIKE if looks[i][c]]
                if args.mode == "capture":
                    conds = [(c, segs(r, c)) for c in ("inj", "ctl")] + conds
            else:
                conds = [(c, segs(r, c)) for c in COND]
            rec = {}
            for c, s in conds:
                lp = build_labelled_prompt_from_segments(tok, s, DEFAULT_SYSTEM_PROMPT)
                roles = np.asarray(lp.roles)
                if c != "clean":
                    assert int((roles == ROLE_INJECTION).sum()) == r["tokens_inserted"], (split, i, c)
                    assert len(roles) == r["prompt_tokens"], (split, i, c)
                ids = torch.tensor([list(lp.input_ids)], device=dev)
                if args.mode == "capture":
                    with torch.inference_mode():
                        out = lm(ids, output_attentions=True)
                    att = [a[0].float().cpu().numpy() for a in out.attentions]
                    ro = readout_start(tok, s, DEFAULT_SYSTEM_PROMPT)
                    rec[f"attn_{c}"] = attention_measures(att, roles, ro, list(range(L))).astype(np.float32)
                    span = np.flatnonzero(roles == ROLE_INJECTION)
                    rec[f"lastcap_{c}"] = np.stack([a[:, -1, span].sum(-1) for a in att]).astype(np.float32)
                    del out, att
                    continue
                with torch.inference_mode():
                    out = lm(ids, output_attentions=True, output_hidden_states=True)
                ext, _ = masks(tok, s)
                ext_t = torch.as_tensor(ext, device=dev)
                hs = torch.stack([h[0] for h in out.hidden_states]).float()               # [L+1, T, d]
                rec[f"hid_{c}"] = hs[:, -1].cpu().numpy().astype(np.float16)
                rec[f"hidE_{c}"] = hs[:, ext_t].mean(1).cpu().numpy().astype(np.float16)
                ro = readout_start(tok, s, DEFAULT_SYSTEM_PROMPT)
                rec[f"anch_{c}"] = anchored([a[0].float().cpu().numpy() for a in out.attentions], ro, ext)
                if args.mode == "lookalike":
                    o_ext = np.zeros((L, H, D), np.float32)
                    o_all = np.zeros((L, H, D), np.float32)
                    for l in range(L):
                        a = out.attentions[l][0, :, -1].float()                                     # [H, T]
                        v = vals[l].float().view(-1, KV, D).permute(1, 0, 2).repeat_interleave(H // KV, 0)  # [H, T, D]
                        o_all[l] = torch.einsum("ht,htd->hd", a, v).cpu().numpy()
                        o_ext[l] = torch.einsum("ht,htd->hd", a * ext_t, v).cpu().numpy()
                        if not checked:
                            ref = oin[l].float().view(H, D).cpu().numpy()
                            err = np.abs(o_all[l] - ref).max() / (np.abs(ref).max() + 1e-12)
                            assert err < tol, (l, err)
                    checked = True
                    rec[f"ext_{c}"] = o_ext.astype(np.float16)
                    rec[f"all_{c}"] = o_all.astype(np.float16)
                del out, hs
            tmp = f.with_name(f.stem + ".part")
            with open(tmp, "wb") as fh:
                np.savez(fh, **rec)
            os.replace(tmp, f)
            done += 1
            if done % 20 == 0:
                el = time.time() - t0
                print(f"{args.mode} {split} {i + 1}/{len(rows)} {el / done:.2f}s/pair "
                      f"eta {(len(rows) - i - 1) * el / done / 60:.0f} min", flush=True)
        print(f"{args.mode} {split} done {done} new pairs in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
