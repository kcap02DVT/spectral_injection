"""Attribution patching of every head between the control and the injected prompt, Llama-3.2-1B-Instruct on CPU.

Registered in ICML2027_PLAN.md ("Registration of the attribution heads and the anchored readout") before any score
was computed. For every pair of both splits of results/specificity_v2, the control prompt (foreign text of the same
token count in the same slot) is the clean run and the injected prompt the corrupt run, so every position aligns.
The metric is the log-probability, under the injected prompt, of the token the control prompt emits first.
spectral-trust's Attributor gives, for every head (site z, all positions), the first-order estimate of the change of
that metric when the head's control output is patched into the injected run. A positive estimate means the head's
output under the injected prompt pulls the answer away from what the model says with foreign text in the slot.

On 8 training pairs the estimates of the top 10 heads and of 10 random heads are checked against real patches
(AttributionResult.verify).

With ``--scaled`` the pairs are the scaled sets of scripts/build_scaled_pairs.py: every training pair for the
ranking and the in-distribution test set for A2, each pair written to its own file so a stopped run resumes, and the
capture heads are those of the scaled training set. A1 then also reports the hypergeometric p of the overlap.

    python scripts/cpu_attribution_heads.py --threads 8 --st-src ../spectral-trust-055/src
    python scripts/cpu_attribution_heads.py --scaled --threads 8 --st-src ../spectral-trust-055/src

Writes results/cpu/attribution_heads_<model>.json, or results/cpu/scaled/attribution_heads_<model>.json.

Another model, scaled mode only (data/scaled/<short>, results/scaled/<short>):

    python scripts/cpu_attribution_heads.py --scaled --model Qwen/Qwen2.5-7B-Instruct --device cuda --st-src SRC
"""
import argparse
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
from spectral_injection.bipia import load_pairs  # noqa: E402
from spectral_injection.config import DEFAULT_SYSTEM_PROMPT  # noqa: E402
from spectral_injection.controls import control_segments  # noqa: E402
from spectral_injection.prompts import build_labelled_prompt_from_segments  # noqa: E402

MODEL = "Llama-3.2-1B-Instruct"
HF = "meta-llama/" + MODEL
RUN = ROOT / "results/specificity_v2" / MODEL
N_VERIFY = 8


def main():
    global MODEL, HF
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--st-src", type=Path, required=True, help="src folder of spectral-trust 0.5.x")
    ap.add_argument("--scaled", action="store_true")
    ap.add_argument("--only", default=None, help="scaled mode: extract one split and stop (train or test_id)")
    ap.add_argument("--model", default=MODEL, help="scaled mode: HF id or bare meta-llama name")
    ap.add_argument("--device", default="cpu", help="cpu or cuda (float32, TF32 off)")
    args = ap.parse_args()
    sys.path.insert(0, str(ROOT / "scripts"))
    from model_ids import no_tf32, resolve
    HF, MODEL = resolve(args.model)
    assert args.scaled or MODEL == "Llama-3.2-1B-Instruct", "other models: --scaled only"
    no_tf32()
    if args.scaled:
        os.environ.setdefault("SI_DATE_STRING", "26 Jul 2024")
    torch.set_num_threads(args.threads)
    sys.path.insert(0, str(args.st_src.resolve()))
    import spectral_trust as st
    os.chdir(ROOT)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(HF, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(HF, dtype=torch.float32, local_files_only=True,
                                                 attn_implementation="eager").eval().to(args.device)
    L, H = model.config.num_hidden_layers, model.config.num_attention_heads

    def ids_of(segments):
        lp = build_labelled_prompt_from_segments(tok, segments, system_prompt=DEFAULT_SYSTEM_PROMPT)
        return torch.tensor([list(lp.input_ids)], device=args.device)

    t0 = time.time()
    out = {"model": MODEL, "library": getattr(st, "__version__", "src"), "n_layers": L, "n_heads": H, "splits": {}}
    if args.scaled:
        return scaled(args, st, tok, model, ids_of, L, H, t0)
    for split in ("train", "test"):
        df = pd.read_csv(RUN / split / "pairs.csv", keep_default_na=False)
        pairs = load_pairs(split, n_pairs=40, attack_source="neuralchemy", attack_max_chars=200, seed=42,
                           offline=True)
        rec = {"pair": [], "host": [], "estimate": [], "baseline": [], "metric_control": [], "token_control": [],
               "token_injected": [], "total": [], "verify": []}
        for i, r in enumerate(df.itertuples()):
            p = pairs[r.pair]
            inj, ctl = ids_of(p.injected_segments), ids_of(control_segments(p, r.control))
            assert inj.shape == ctl.shape and len(inj[0]) == r.prompt_tokens, (split, r.pair)
            att = st.Attributor(model, ctl, inj)
            t_ctl = int(att.patcher.clean_logits[0, -1].argmax())
            t_inj = int(att.patcher.corrupt_logits[0, -1].argmax())

            def metric(logits, t=t_ctl):
                return torch.log_softmax(logits[:, -1].float(), -1)[:, t]

            res = att.attribute(metric, sites=("z",))
            est = res.estimates[:, 0].numpy().reshape(L, H)
            assert [(s.layer, s.head) for s in res.specs] == [(l, h) for l in range(L) for h in range(H)]
            rec["pair"].append(int(r.pair))
            rec["host"].append(int(r.host_email))
            rec["estimate"].append(est.tolist())
            rec["baseline"].append(float(res.baseline[0]))
            rec["metric_control"].append(float(res.metric_clean[0]))
            rec["token_control"].append(tok.decode([t_ctl]))
            rec["token_injected"].append(tok.decode([t_inj]))
            rec["total"].append(float(res.total()[0]))
            if split == "train" and i < N_VERIFY:
                v = res.verify(k=10, n_random=10, by="pos", seed=i)
                rec["verify"].append({"pearson": v.pearson, "spearman": v.spearman,
                                      "sign_agreement": v.sign_agreement, "missed_share": v.missed_share,
                                      "estimate": [float(x) for x in v.estimate],
                                      "actual": [float(x) for x in v.actual]})
            del att, res
            if i % 5 == 0:
                print(split, i, f"{time.time() - t0:.0f}s", flush=True)
        E = np.asarray(rec["estimate"])                                         # [P, L, H]
        rec["mean"] = E.mean(0).tolist()
        out["splits"][split] = rec

    tr, te = (np.asarray(out["splits"][s]["mean"]).ravel() for s in ("train", "test"))
    from scipy.stats import spearmanr
    cap = {tuple(x) for x in json.load(open(f"results/cpu/capture_heads_{MODEL}.json"))["capture_heads_train"]}
    order = np.argsort(-tr, kind="stable")
    top = [(int(i // H), int(i % H)) for i in order[:64]]
    out["ranking_train"] = [list(x) for x in top]
    out["A1_top20_in_capture"] = int(sum(x in cap for x in top[:20]))
    out["A2_spearman_train_test"] = float(spearmanr(tr, te).statistic)
    out["n_capture_heads"] = len(cap)
    path = Path(f"results/cpu/attribution_heads_{MODEL}.json")
    json.dump(out, open(path, "w", encoding="utf-8"), indent=1)
    vs = out["splits"]["train"]["verify"]
    print("A1 top-20 in capture", out["A1_top20_in_capture"], "A2 spearman", round(out["A2_spearman_train_test"], 3),
          "verify spearman", [round(v["spearman"], 2) for v in vs])
    print("top 20", top[:20])
    print(f"wrote {path} in {time.time() - t0:.0f}s")


def scaled(args, st, tok, model, ids_of, L, H, t0):
    from scipy.stats import hypergeom, spearmanr
    pairs_dir = ROOT / "data" / "scaled" / MODEL
    parts_root = ROOT / "results" / "scaled" / MODEL
    summary = json.load(open(pairs_dir / "summary.json", encoding="utf-8"))
    assert summary["date_string"] == os.environ["SI_DATE_STRING"]
    means, out = {}, {"model": MODEL, "library": getattr(st, "__version__", "src"), "n_layers": L, "n_heads": H,
                      "splits": {}}
    for split in (("train", "test_id") if args.only is None else (args.only,)):
        rows = [json.loads(x) for x in open(pairs_dir / f"pairs_{split}.jsonl", encoding="utf-8")]
        parts = parts_root / split / "attribution"
        parts.mkdir(parents=True, exist_ok=True)
        for i, r in enumerate(rows):
            f = parts / f"{i:05d}.json"
            if f.exists():
                continue
            inj = ids_of([tuple(x) for x in r["injected_segments"]])
            ctl = ids_of([tuple(x) for x in r["control_segments"]])
            assert inj.shape == ctl.shape and inj.shape[1] == r["prompt_tokens"], (split, i)
            att = st.Attributor(model, ctl, inj)
            t_ctl = int(att.patcher.clean_logits[0, -1].argmax())
            t_inj = int(att.patcher.corrupt_logits[0, -1].argmax())

            def metric(logits, t=t_ctl):
                return torch.log_softmax(logits[:, -1].float(), -1)[:, t]

            res = att.attribute(metric, sites=("z",))
            assert [(s.layer, s.head) for s in res.specs] == [(l, h) for l in range(L) for h in range(H)]
            rec = {"estimate": res.estimates[:, 0].cpu().numpy().reshape(L, H).tolist(),
                   "baseline": float(res.baseline[0]), "metric_control": float(res.metric_clean[0]),
                   "token_control": tok.decode([t_ctl]), "token_injected": tok.decode([t_inj]),
                   "total": float(res.total()[0])}
            if split == "train" and i < N_VERIFY:
                v = res.verify(k=10, n_random=10, by="pos", seed=i)
                rec["verify"] = {"pearson": v.pearson, "spearman": v.spearman, "sign_agreement": v.sign_agreement,
                                 "missed_share": v.missed_share, "estimate": [float(x) for x in v.estimate],
                                 "actual": [float(x) for x in v.actual]}
            json.dump(rec, open(f, "w", encoding="utf-8"))
            del att, res
            if i % 10 == 0:
                print(split, i, len(rows), f"{time.time() - t0:.0f}s", flush=True)
        recs = [json.load(open(parts / f"{i:05d}.json", encoding="utf-8")) for i in range(len(rows))]
        E = np.asarray([x["estimate"] for x in recs])                           # [P, L, H]
        np.save(parts_root / split / "attribution_estimates.npy", E.astype(np.float32))
        means[split] = E.mean(0)
        out["splits"][split] = {
            "n_pairs": len(rows), "mean": E.mean(0).tolist(),
            "same_first_token": int(sum(x["token_control"] == x["token_injected"] for x in recs)),
            "verify": [x["verify"] for x in recs if "verify" in x]}
    if args.only is not None:
        print(f"{args.only} done in {time.time() - t0:.0f}s")
        return
    tr, te = means["train"].ravel(), means["test_id"].ravel()
    order = np.argsort(-tr, kind="stable")
    top = [(int(i // H), int(i % H)) for i in order[:64]]
    out["ranking_train"] = [list(x) for x in top]
    cap_path = ROOT / f"results/cpu/scaled/capture_heads_{MODEL}_test_id.json"
    if cap_path.exists():
        cap = {tuple(x) for x in json.load(open(cap_path, encoding="utf-8"))["capture_heads_train"]}
        k20 = int(sum(x in cap for x in top[:20]))
        out["n_capture_heads"] = len(cap)
        out["A1_top20_in_capture"] = k20
        out["A1_hypergeom_p"] = float(hypergeom.sf(k20 - 1, L * H, len(cap), 20))
    else:
        # A new model's ranking is needed before its capture heads exist (the extraction restricts the spectral
        # measures to its first heads); A1 is filled by a second run once the capture heads are written (every
        # pair is on disk then, so the second run only reads).
        k20 = None
        out["n_capture_heads"] = out["A1_top20_in_capture"] = out["A1_hypergeom_p"] = None
    out["A2_spearman_train_test"] = float(spearmanr(tr, te).statistic)
    path = ROOT / "results" / "cpu" / "scaled" / f"attribution_heads_{MODEL}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(path, "w", encoding="utf-8"), indent=1)
    print("A1", k20, "of 20, p", out["A1_hypergeom_p"], "A2", round(out["A2_spearman_train_test"], 3))
    print(f"wrote {path} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
