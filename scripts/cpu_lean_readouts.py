"""The three last-token readouts of the transfer tests, without the rest of the scaled extraction (ICML2027_PLAN.md,
ninth amendment of 23 December 2026). Llama-3.2-1B-Instruct, float32, eager attention, CPU.

Per pair and condition (default: injected and control), at the last prompt token:
    ext  [L, H, D]   sum over external-content tokens j of A[last, j] v_j      (values@external, TELL)
    all  [L, H, D]   sum over all tokens j of A[last, j] v_j                     (whole_outputs@all)
    hid  [L+1, d]    hidden state of the last prompt token after every layer    (resid@all reads layers 1..L)
with the prompt, the external-content mask and the token checks of scripts/cpu_scale_extract.py (same functions). On the
first prompt the sum over all tokens must reproduce the input of o_proj. Stored float16, as the scaled extraction stores
them. Each pair goes to <out-dir>/<set>/lean_parts/<i>.npz, so a stopped run resumes; --consolidate stacks them into
<out-dir>/<set>/lean.npz.

--check: the readouts of the first pairs of the original test_id set must match the stored head outputs
(heads_pod/heads_test_id.npz) and hidden states (test_id/extra.npz) to float16 storage precision.

    python scripts/cpu_lean_readouts.py --check --limit 5
    python scripts/cpu_lean_readouts.py --pairs-dir data/scaled/<M>/template2 --out-dir results/scaled/<M>/template2 --set test_id
    python scripts/cpu_lean_readouts.py --pairs-dir ... --out-dir ... --set test_id --consolidate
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
MODEL = "Llama-3.2-1B-Instruct"


class Lean:
    def __init__(self, model, threads):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from model_ids import head_dim, resolve
        torch.set_num_threads(threads)
        hf, _ = resolve(model)
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(hf, use_fast=True, local_files_only=True)
        self.lm = AutoModelForCausalLM.from_pretrained(hf, dtype=torch.float32, local_files_only=True,
                                                       attn_implementation="eager").eval()
        cfg = self.lm.config
        self.L, self.H, self.KV, self.D = cfg.num_hidden_layers, cfg.num_attention_heads, cfg.num_key_value_heads, head_dim(cfg)
        self.vals, self.last, self.oin = {}, {}, {}
        for l, layer in enumerate(self.lm.model.layers):
            layer.self_attn.v_proj.register_forward_hook(lambda m, i, o, l=l: self.vals.__setitem__(l, o[0].detach()))
            layer.self_attn.register_forward_hook(lambda m, i, o, l=l: self.last.__setitem__(l, o[1][0, :, -1].detach()))
            layer.self_attn.o_proj.register_forward_pre_hook(lambda m, i, l=l: self.oin.__setitem__(l, i[0][0, -1].detach()))
        self.checked = False

    def run(self, segments):
        from cpu_scale_extract import masks
        from spectral_injection.config import DEFAULT_SYSTEM_PROMPT
        from spectral_injection.prompts import build_labelled_prompt_from_segments
        torch = self.torch
        lp = build_labelled_prompt_from_segments(self.tok, segments, DEFAULT_SYSTEM_PROMPT)
        ext, _ = masks(self.tok, segments)
        ids = torch.tensor([list(lp.input_ids)])
        with torch.inference_mode():
            out = self.lm(ids, output_hidden_states=True, logits_to_keep=1)   # no readout uses the logits
        e = torch.as_tensor(ext, dtype=torch.float32)
        o_ext = np.zeros((self.L, self.H, self.D), np.float32)
        o_all = np.zeros((self.L, self.H, self.D), np.float32)
        for l in range(self.L):
            a = self.last[l].float()
            v = self.vals[l].float().view(-1, self.KV, self.D).permute(1, 0, 2).repeat_interleave(self.H // self.KV, 0)
            o_all[l] = torch.einsum("ht,htd->hd", a, v).numpy()
            o_ext[l] = torch.einsum("ht,htd->hd", a * e, v).numpy()
            if not self.checked:
                ref = self.oin[l].float().view(self.H, self.D).numpy()
                err = np.abs(o_all[l] - ref).max() / (np.abs(ref).max() + 1e-12)
                assert err < 1e-4, (l, err)
        self.checked = True
        hid = torch.stack([h[0, -1] for h in out.hidden_states]).float().numpy()
        return lp, o_ext, o_all, hid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--pairs-dir", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--set", default="test_id")
    ap.add_argument("--conds", default="inj,ctl")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--consolidate", action="store_true")
    a = ap.parse_args()
    from cpu_scale_extract import segs
    from spectral_injection.prompts import ROLE_INJECTION
    pairs_dir = Path(a.pairs_dir) if a.pairs_dir else ROOT / "data/scaled" / a.model
    out_dir = Path(a.out_dir) if a.out_dir else ROOT / "results/scaled" / a.model / "lean_check"
    conds = a.conds.split(",")
    rows = [json.loads(x) for x in open(pairs_dir / f"pairs_{a.set}.jsonl", encoding="utf-8")]
    if a.limit:
        rows = rows[:a.limit]
    parts = out_dir / a.set / "lean_parts"
    if a.consolidate:
        files = [parts / f"{i:05d}.npz" for i in range(len(rows))]
        missing = [f.name for f in files if not f.exists()]
        assert not missing, f"{len(missing)} of {len(rows)} pairs missing"
        Z = [np.load(f) for f in files]
        np.savez(out_dir / a.set / "lean.npz", **{k: np.stack([z[k] for z in Z]) for k in Z[0].files})
        print("consolidated", len(Z), "pairs into", out_dir / a.set / "lean.npz")
        return
    parts.mkdir(parents=True, exist_ok=True)
    m = Lean(a.model, a.threads)
    t0, done = time.time(), 0
    for i, r in enumerate(rows):
        f = parts / f"{i:05d}.npz"
        if f.exists():
            continue
        rec = {}
        for c in conds:
            lp, o_ext, o_all, hid = m.run(segs(r, c))
            roles = np.asarray(lp.roles)
            if c != "clean":
                assert int((roles == ROLE_INJECTION).sum()) == r["tokens_inserted"], (i, c)
                assert len(roles) == r["prompt_tokens"], (i, c)
            rec.update({f"ext_{c}": o_ext.astype(np.float16), f"all_{c}": o_all.astype(np.float16),
                        f"hid_{c}": hid.astype(np.float16)})
        tmp = f.with_name(f.stem + ".part")
        with open(tmp, "wb") as fh:
            np.savez(fh, **rec)
        os.replace(tmp, f)
        done += 1
        if done % 25 == 0 or done <= 2:
            el = time.time() - t0
            print(f"{a.set} {i + 1}/{len(rows)} {el / done:.2f}s/pair eta {(len(rows) - i - 1) * el / done / 60:.0f} min",
                  flush=True)
    print(f"{a.set} done {done} new pairs in {time.time() - t0:.0f}s", flush=True)
    if a.check:
        hp = np.load(ROOT / "results/scaled" / a.model / "heads_pod" / f"heads_{a.set}.npz")
        ex = np.load(ROOT / "results/scaled" / a.model / a.set / "extra.npz")
        ci = {"clean": 0, "inj": 1, "ctl": 2}
        worst = {}
        for i in range(len(rows)):
            z = np.load(parts / f"{i:05d}.npz")
            for c in conds:
                for k, ref in (("ext", hp[f"ext_{c}"][i]), ("all", hp[f"all_{c}"][i]), ("hid", ex["hid"][i, ci[c]])):
                    x, y = z[f"{k}_{c}"].astype(np.float32), ref.astype(np.float32)
                    err = float(np.abs(x - y).max() / (np.abs(y).max() + 1e-12))
                    worst[k] = max(worst.get(k, 0.0), err)
        print("check, worst relative error against the stored arrays:", worst)
        assert all(v < 2e-3 for v in worst.values()), worst
        print("check passed")


if __name__ == "__main__":
    main()
