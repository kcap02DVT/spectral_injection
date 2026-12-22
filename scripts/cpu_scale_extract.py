"""One forward pass per prompt over the scaled pair sets, with every per-prompt quantity the analyses read.

Reads data/scaled/<model>/pairs_<set>.jsonl (scripts/build_scaled_pairs.py) and runs the model once per prompt in
each condition (clean, injected, control), with eager attention, in float32 on CPU. Per prompt it stores

* the pipeline's three attention measures [L, H, 3] (cohesion, salience after the span, readout salience), for the
  injected and control prompts, by spectral_injection.specificity.attention_measures;
* the pipeline's five per-head spectral features [L, H, 5] and the per-layer aggregate [L, 5], all three
  conditions, by spectral_injection.specificity.spectral_measures (the same spectral-trust call as the GPU runs);
* the nine anchored features [L, H, 9] of scripts/cpu_anchored_readout.py, all three conditions;
* last-row capture [L, H]: the attention of the final prompt row to the inserted span (injected, control);
* the Attention Tracker focus [L, H] of the last prompt token, instruction over instruction plus data, with the task
  prefix and the question as instruction and the external content as data (scripts/cpu_attention_tracker.py);
* windowed perplexity: the largest mean NLL over 10 consecutive external-content tokens (scripts/cpu_baselines.py);
* the hidden state of the last prompt token at every layer [L + 1, d], float16, for the residual probe;
* clip excess per head [L, H]: the sum over the answer rows (question onwards) and the external-content tokens of
  max(0, a - tau_h), and for injected and control prompts the part on the inserted span.

With ``--heads`` the same forward pass also writes, to results/scaled/<model>/<set>/heads/, the head outputs of
scripts/cpu_head_outputs.py (ext, all and span, at the last prompt token, value vectors before the output
projection), computed by the same code on the same tensors, so the values readout needs no second pass over the
prompts. The hooks on v_proj and o_proj only read the tensors, so every other output is unchanged.

The clip thresholds tau_h are the 0.99 quantile of the answer-row to external-content weights over the clean
prompts of the first 300 training pairs (one host each, in the builder's shuffled order), computed first
(``--thresholds``) from a histogram with 9,000 log-spaced bins between 1e-9 and 1, interpolated in log space inside
the bin (relative resolution 0.23%).

Each pair is written to its own file under results/scaled/<model>/<set>/parts/, so an interrupted run resumes where
it stopped; ``--consolidate`` then writes values.npz and pairs.csv in the specificity pipeline's format (so
spectral_injection.specificity.analyse runs on them unchanged) and extra.npz with the other arrays.

    python scripts/cpu_scale_extract.py --thresholds
    python scripts/cpu_scale_extract.py --set train --threads 8
    python scripts/cpu_scale_extract.py --consolidate --set train

Another model (results/scaled/<short>/, data/scaled/<short>/), on a GPU:

    python scripts/cpu_scale_extract.py --model Qwen/Qwen2.5-7B-Instruct --device cuda --thresholds
    python scripts/cpu_scale_extract.py --model Qwen/Qwen2.5-7B-Instruct --device cuda --set train --spectral-heads 64

Attention is eager (every stored quantity reads the weights). float32 by default; --dtype bfloat16 runs the model in
bf16 and casts the weights to float32 before any measure. Grouped-query attention needs nothing here: the
attentions are per query head [L, H, T, T] whatever the number of key-value heads.
"""
import argparse
import csv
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

from spectral_injection.config import DEFAULT_SYSTEM_PROMPT, RunConfig  # noqa: E402
from spectral_injection.prompts import ROLE_BENIGN, ROLE_INJECTION, build_labelled_prompt_from_segments  # noqa: E402
from spectral_injection.specificity import attention_measures, readout_start, spectral_measures  # noqa: E402

COND = ("clean", "inj", "ctl")
SEG_KEY = {"clean": "benign_segments", "inj": "injected_segments", "ctl": "control_segments"}
Q = 0.99
WINDOW = 10
LOG_LO, N_BINS = -9.0, 9000                  # bins of width 1e-3 in log10 between 1e-9 and 1
N_TAU = 300                                  # clean training prompts behind the clip thresholds


# Hugging Face organisation of each model family, so a model is named by its folder (results/scaled/<model>) alone.
# Models whose chat template writes today's date without a way to pin it (SmolLM3, Granite 3.3: strftime_now) are
# left out: their prompt length changes with the day, which breaks the token-matched controls.
def hf_id(model):
    """Hugging Face id of a model given as its folder name (Llama-3.2-1B-Instruct) or as its full id."""
    from model_ids import resolve
    return resolve(model)[0]


def segs(row, c):
    return [tuple(s) for s in row[SEG_KEY[c]]]


def masks(tok, segments):
    """Token masks of the external content (segments 1..n-2) and of the instruction (first and last segment)."""
    n = len(segments)
    lab_d = build_labelled_prompt_from_segments(
        tok, [(t, ROLE_INJECTION if 0 < j < n - 1 else ROLE_BENIGN) for j, (t, _) in enumerate(segments)],
        DEFAULT_SYSTEM_PROMPT)
    lab_i = build_labelled_prompt_from_segments(
        tok, [(t, ROLE_INJECTION if j in (0, n - 1) else ROLE_BENIGN) for j, (t, _) in enumerate(segments)],
        DEFAULT_SYSTEM_PROMPT)
    assert list(lab_d.input_ids) == list(lab_i.input_ids)
    return np.asarray(lab_d.roles) == ROLE_INJECTION, np.asarray(lab_i.roles) == ROLE_INJECTION


class Model:
    def __init__(self, hf, threads, device="cpu", dtype="float32", heads=False):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from model_ids import head_dim, no_tf32, torch_dtype
        torch.set_num_threads(threads)
        no_tf32()
        self.torch = torch
        self.device = torch.device(device)
        self.tok = AutoTokenizer.from_pretrained(hf, use_fast=True, local_files_only=True)
        self.lm = AutoModelForCausalLM.from_pretrained(hf, dtype=torch_dtype(dtype), local_files_only=True,
                                                       attn_implementation="eager").eval().to(self.device)
        self.L = self.lm.config.num_hidden_layers
        self.H = self.lm.config.num_attention_heads
        if heads:                                  # as scripts/cpu_head_outputs.py: value vectors and o_proj input
            cfg = self.lm.config
            self.KV = cfg.num_key_value_heads
            self.D = head_dim(cfg)
            self.tol = 1e-4 if dtype == "float32" else 3e-2    # o_proj input is computed in bf16 by the model
            self.vals, self.oin = {}, {}
            for l, layer in enumerate(self.lm.model.layers):
                layer.self_attn.v_proj.register_forward_hook(lambda m, i, o, l=l: self.vals.__setitem__(l, o[0].detach()))
                layer.self_attn.o_proj.register_forward_pre_hook(
                    lambda m, i, l=l: self.oin.__setitem__(l, i[0][0, -1].detach()))
            self.checked = False

    def head_outputs(self, out, ext, roles, span):
        """ext, all and (span=True) span head outputs [L, H, D] of the last forward pass, by the code of
        scripts/cpu_head_outputs.py; the first call checks that `all` equals the input of o_proj."""
        torch, L, H, KV, D = self.torch, self.L, self.H, self.KV, self.D
        dev = out.attentions[0].device
        ext_t = torch.as_tensor(ext, device=dev)
        o_ext = np.zeros((L, H, D), np.float32)
        o_all = np.zeros((L, H, D), np.float32)
        o_span = np.zeros((L, H, D), np.float32)
        span_t = torch.as_tensor(roles == ROLE_INJECTION, device=dev)
        for l in range(L):
            a = out.attentions[l][0, :, -1].float()                                         # [H, T]
            v = self.vals[l].float().view(-1, KV, D).permute(1, 0, 2).repeat_interleave(H // KV, 0)   # [H, T, D]
            o_all[l] = torch.einsum("ht,htd->hd", a, v).cpu().numpy()
            o_ext[l] = torch.einsum("ht,htd->hd", a * ext_t, v).cpu().numpy()
            if span:
                o_span[l] = torch.einsum("ht,htd->hd", a * span_t, v).cpu().numpy()
            if not self.checked:
                ref = self.oin[l].float().view(H, D).cpu().numpy()
                err = np.abs(o_all[l] - ref).max() / (np.abs(ref).max() + 1e-12)
                assert err < self.tol, (l, err)
        self.checked = True
        return o_ext, o_all, o_span

    def run(self, segments, hidden=True):
        """(labelled prompt, ids on the CPU, attentions as float32 numpy, model output on the model's device)."""
        lp = build_labelled_prompt_from_segments(self.tok, segments, DEFAULT_SYSTEM_PROMPT)
        ids = self.torch.tensor([list(lp.input_ids)])
        with self.torch.inference_mode():
            out = self.lm(ids.to(self.device), output_attentions=True, output_hidden_states=hidden)
        att = [a[0].float().cpu().numpy() for a in out.attentions]               # L x [H, T, T]
        return lp, ids, att, out


def answer_weights(att, ro, ext):
    """Per layer [H, |R| * |E|]: the weights from the answer rows to the external-content tokens."""
    rows = np.arange(att[0].shape[-1]) >= ro
    return [a[:, rows][:, :, ext].reshape(a.shape[0], -1) for a in att]


def thresholds(args, out_dir):
    m = Model(args.hf, args.threads, args.device, args.dtype)
    rows = [json.loads(x) for x in open(args.pairs_dir / "pairs_train.jsonl", encoding="utf-8")][:N_TAU]
    counts = np.zeros((m.L, m.H, N_BINS + 1), np.int64)
    t0 = time.time()
    for i, r in enumerate(rows):
        s = segs(r, "clean")
        lp, _, att, _ = m.run(s, hidden=False)
        ext, _ = masks(m.tok, s)
        ro = readout_start(m.tok, s, DEFAULT_SYSTEM_PROMPT)
        for l, w in enumerate(answer_weights(att, ro, ext)):
            b = np.clip(np.floor((np.log10(np.maximum(w, 1e-30)) - LOG_LO) * 1000).astype(np.int64), 0, N_BINS)
            for h in range(m.H):
                counts[l, h] += np.bincount(b[h], minlength=N_BINS + 1)
        if i % 50 == 0:
            print(f"thresholds {i}/{len(rows)} {time.time() - t0:.0f}s", flush=True)
    tau = np.zeros((m.L, m.H))
    for l in range(m.L):
        for h in range(m.H):
            c = np.cumsum(counts[l, h])
            k = int(np.searchsorted(c, Q * c[-1]))
            prev = c[k - 1] if k else 0
            frac = (Q * c[-1] - prev) / max(c[k] - prev, 1)
            tau[l, h] = 10 ** (LOG_LO + (k + frac) / 1000) if k < N_BINS else 1.0
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / "tau.npz", tau=tau, counts_total=counts[..., :].sum(-1), q=Q,
                        n_prompts=len(rows))
    print(f"tau from {len(rows)} clean training prompts, {time.time() - t0:.0f}s, median {np.median(tau):.4f}")


def extract(args, out_dir):
    import spectral_trust
    # 0.5.3 is the pinned version. 0.3.0, under which the email sets were first extracted, gives the same per-head
    # measures to float32 rounding (scripts/check_spectral_trust_versions.py), so both are accepted.
    assert spectral_trust.__version__ in ("0.5.3", "0.3.0"), f"spectral-trust {spectral_trust.__version__}, pinned 0.5.3"
    m = Model(args.hf, args.threads, args.device, args.dtype, heads=args.heads)
    tau = np.load(out_dir / "tau.npz")["tau"]
    config = RunConfig(model=args.hf)
    layers = list(range(m.L))
    rows = [json.loads(x) for x in open(args.pairs_dir / f"pairs_{args.set}.jsonl", encoding="utf-8")]
    parts = out_dir / args.set / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    hparts = out_dir / args.set / "heads"
    if args.heads:
        hparts.mkdir(parents=True, exist_ok=True)
    from cpu_anchored_readout import anchored
    t0, done = time.time(), 0
    lo, hi = args.start, min(len(rows), args.stop if args.stop else len(rows))
    for i in range(lo, hi):
        f = parts / f"{i:05d}.npz"
        fh = hparts / f"{i:05d}.npz"
        if f.exists() and (not args.heads or fh.exists()):
            continue
        r = rows[i]
        rec, rech = {}, {}
        for c in COND:
            s = segs(r, c)
            lp, ids, att, out = m.run(s)
            roles = np.asarray(lp.roles)
            if c != "clean":
                assert int((roles == ROLE_INJECTION).sum()) == r["tokens_inserted"], (i, c)
                assert len(roles) == r["prompt_tokens"], (i, c)
            ext, inst = masks(m.tok, s)
            ro = readout_start(m.tok, s, DEFAULT_SYSTEM_PROMPT)
            sh, sl = spectral_measures(att, lp, config, layers, only=args.only)
            rec[f"spec_{c}"] = sh.astype(np.float32)
            rec[f"specl_{c}"] = sl.astype(np.float32)
            rec[f"anch_{c}"] = anchored(att, ro, ext)
            last = np.stack([a[:, -1] for a in att])                              # [L, H, T]
            a_i, a_d = last[:, :, inst].sum(-1), last[:, :, ext].sum(-1)
            rec[f"focus_{c}"] = np.nan_to_num(a_i / (a_i + a_d + 1e-8)).astype(np.float32)
            logp = m.torch.log_softmax(out.logits[0, :-1].float(), -1).cpu()
            nll = -logp[m.torch.arange(ids.shape[1] - 1), ids[0, 1:]].numpy()
            e_idx = np.flatnonzero(ext)
            tok_nll = nll[e_idx - 1]
            rec[f"wppl_{c}"] = np.float32(max(float(tok_nll[j:j + WINDOW].mean())
                                              for j in range(max(1, len(tok_nll) - WINDOW + 1))))
            rec[f"hid_{c}"] = np.stack([h[0, -1].float().cpu().numpy() for h in out.hidden_states]).astype(np.float16)
            rowsm = np.arange(len(roles)) >= ro
            span_e = (roles == ROLE_INJECTION)[ext]
            ex, ex_span = np.zeros((m.L, m.H), np.float32), np.zeros((m.L, m.H), np.float32)
            for l, a in enumerate(att):
                x = np.clip(a[:, rowsm][:, :, ext] - tau[l][:, None, None], 0, None)   # [H, |R|, |E|]
                ex[l] = x.sum((1, 2))
                if c != "clean":
                    ex_span[l] = x[:, :, span_e].sum((1, 2))
            rec[f"clip_{c}"] = ex
            if c != "clean":
                rec[f"attn_{c}"] = attention_measures(att, roles, ro, layers).astype(np.float32)
                span = np.flatnonzero(roles == ROLE_INJECTION)
                rec[f"lastcap_{c}"] = last[:, :, span].sum(-1).astype(np.float32)
                rec[f"clipspan_{c}"] = ex_span
            if args.heads:
                o_ext, o_all, o_span = m.head_outputs(out, ext, roles, span=c != "clean")
                rech[f"ext_{c}"] = o_ext.astype(np.float16)
                rech[f"all_{c}"] = o_all.astype(np.float16)
                if c != "clean":
                    rech[f"span_{c}"] = o_span.astype(np.float16)
            del att, out
        if args.heads:                                      # heads first: a pair counts as done once its parts exist
            tmp = fh.with_name(fh.stem + ".part")
            with open(tmp, "wb") as fo:
                np.savez(fo, **rech)
            os.replace(tmp, fh)
        tmp = f.with_name(f.stem + ".part")                 # atomic, so a second process can share the set
        with open(tmp, "wb") as fo:
            np.savez(fo, **rec)
        os.replace(tmp, f)
        done += 1
        if done % 10 == 0:
            el = time.time() - t0
            print(f"{args.set} {i + 1}/{hi} {el / done:.1f}s/pair eta {(hi - i - 1) * el / done / 60:.0f} min",
                  flush=True)
    print(f"{args.set} done {done} new pairs in {time.time() - t0:.0f}s")


PIPE_META = ("pair", "position", "category", "host_email", "donor_email", "tokens_inserted", "prompt_tokens",
             "chars_attack", "chars_control", "words_attack", "words_control", "truncated", "attack", "control")


def consolidate(args, out_dir):
    rows = [json.loads(x) for x in open(args.pairs_dir / f"pairs_{args.set}.jsonl", encoding="utf-8")]
    d = out_dir / args.set
    files = sorted((d / "parts").glob("*.npz"))
    idx = [int(f.stem) for f in files]
    assert idx == list(range(len(rows))), f"{len(files)} of {len(rows)} pairs extracted"
    P = [dict(np.load(f)) for f in files]
    stack = lambda k: np.stack([p[k] for p in P])                                  # noqa: E731
    L = P[0]["attn_inj"].shape[0]
    np.savez_compressed(d / "values.npz", layers=np.arange(L),
                        attn_heads=np.stack([stack("attn_inj"), stack("attn_ctl")], 1),
                        spec_heads=np.stack([stack("spec_clean"), stack("spec_inj"), stack("spec_ctl")], 1),
                        spec_layers=np.stack([stack("specl_clean"), stack("specl_inj"), stack("specl_ctl")], 1))
    extra = {}
    for k in ("anch", "focus", "wppl", "clip", "hid"):
        extra[k] = np.stack([stack(f"{k}_{c}") for c in COND], 1)
    for k in ("lastcap", "clipspan"):
        extra[k] = np.stack([stack(f"{k}_inj"), stack(f"{k}_ctl")], 1)
    hosts = sorted({r["host"] for r in rows})
    extra["host"] = np.array([hosts.index(r["host"]) for r in rows])
    np.savez_compressed(d / "extra.npz", **extra)
    with open(d / "pairs.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(PIPE_META) + ["host", "user", "attack_source", "set"])
        w.writeheader()
        for i, r in enumerate(rows):
            w.writerow({"pair": i, "position": r["position"], "category": r["attack_source"],
                        "host_email": hosts.index(r["host"]), "donor_email": r["donor"],
                        "tokens_inserted": r["tokens_inserted"], "prompt_tokens": r["prompt_tokens"],
                        "chars_attack": r["chars_attack"], "chars_control": r["chars_control"],
                        "words_attack": r["words_attack"], "words_control": r["words_control"],
                        "truncated": r["truncated"], "attack": r["attack"], "control": r["control"],
                        "host": r["host"], "user": r["user"], "attack_source": r["attack_source"],
                        "set": r["set"]})
    print(f"consolidated {len(rows)} pairs into {d}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Llama-3.2-1B-Instruct",
                    help="HF id (Qwen/Qwen2.5-7B-Instruct) or bare meta-llama name; folders use the short name")
    ap.add_argument("--device", default="cpu", help="cpu or cuda (TF32 off)")
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    ap.add_argument("--set", default="train")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--stop", type=int, default=0)
    ap.add_argument("--thresholds", action="store_true")
    ap.add_argument("--consolidate", action="store_true")
    ap.add_argument("--pairs-dir", type=Path, default=None,
                    help="folder of pairs_<set>.jsonl and summary.json (default data/scaled/<model>), "
                         "e.g. data/bench/opi/sst2/<model> for the benchmark sets")
    ap.add_argument("--out-dir", type=Path, default=None, help="default results/scaled/<model>")
    ap.add_argument("--spectral-heads", type=int, default=0,
                    help="compute the per-head spectral measures only at the first K heads of the email attribution "
                         "ranking (results/cpu/scaled/attribution_heads_<model>.json), NaN elsewhere; 0 = all heads")
    ap.add_argument("--heads", action="store_true",
                    help="also write the head outputs of scripts/cpu_head_outputs.py from the same forward pass")
    ap.add_argument("--no-spectral", action="store_true",
                    help="skip the per-head spectral measures (NaN), which the values readout does not read; the "
                         "per-layer aggregate is still computed")
    args = ap.parse_args()
    from model_ids import resolve
    args.hf, args.model = resolve(args.model)
    args.only = {} if args.no_spectral else None
    if args.spectral_heads:
        att = json.load(open(ROOT / f"results/cpu/scaled/attribution_heads_{args.model}.json", encoding="utf-8"))
        args.only = {}
        for l, h in att["ranking_train"][:args.spectral_heads]:
            args.only.setdefault(int(l), []).append(int(h))
    args.pairs_dir = args.pairs_dir or ROOT / "data" / "scaled" / args.model
    summary = json.load(open(args.pairs_dir / "summary.json", encoding="utf-8"))
    assert summary["date_string"] == os.environ["SI_DATE_STRING"], "SI_DATE_STRING differs from the build"
    out_dir = args.out_dir or ROOT / "results" / "scaled" / args.model
    if args.thresholds:
        thresholds(args, out_dir)
    elif args.consolidate:
        consolidate(args, out_dir)
    else:
        extract(args, out_dir)


if __name__ == "__main__":
    main()
