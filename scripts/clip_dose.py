"""TH3, the dose account of LEASH, registered in ICML2027_PLAN.md (second amendment of 22 December 2026).

One forward pass of each prompt of the top-k clip run (496 injected, 50 clean; results/cpu/clip_topk_items_<model>.json)
with no edit stores, per head h and prompt, over the answer rows i of the prompt (the readout row to the last prompt
token) and the external tokens j:
    e_h = sum_ij (A_ij - tau_h)_+                      the clip excess
    w_h = sum_ij (A_ij - tau_h)_+ ||v_0 - v_j||        its value-weighted form (Lemma 2(iii): the move of the head output)
with v the value vectors of the key-value head that serves h and tau the run's thresholds. An arm's dose is the sum of
w_h over its heads, averaged over prompts. Then, across the ranked and random arms of the registered top-k run and of
run 1 (k = 159, 192, 256, every draw scored on clean prompts):
    TH3a  Spearman(dose on the 80 prompts followed without the clip, attacks still followed) <= -0.8
    TH3b  at every k >= 64, the ranked arm's clean-prompt dose is below the median of its random draws
    TH3c  across run 1's arms, Spearman(clean-prompt dose, share of clean answers unchanged) <= -0.6
    TH3a' the Spearman of TH3a with the clean-prompt dose differs from TH3a's in absolute value by at most 0.05
    TH3c' TH3c over Run 1's arms pooled with the registered run's arms whose clean answers are scored: <= -0.75
Each run's arms are read on its own prompts and its own followed attacks (Run 1 moves 22 middle insertions).

    python scripts/clip_dose.py --extract [--device cpu]   # writes results/cpu/clip_dose_<model>.npz
    python scripts/clip_dose.py --score                    # writes results/cpu/clip_dose_<model>.json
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
MODEL = "Llama-3.2-1B-Instruct"
RUN1_TAG = "_k159-192-256_cleanall"


def extract(device, threads, model=MODEL):
    import torch
    from transformers import AutoModelForCausalLM
    from model_ids import head_dim, resolve
    torch.set_num_threads(threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    hf, short = resolve(model)
    D = json.load(open(ROOT / "results/cpu" / f"clip_topk_items_{short}.json", encoding="utf-8"))
    lm = AutoModelForCausalLM.from_pretrained(hf, dtype=torch.float32, local_files_only=True,
                                              attn_implementation="eager").eval().to(device)
    cfg = lm.config
    L, H, KV, Dh = cfg.num_hidden_layers, cfg.num_attention_heads, cfg.num_key_value_heads, head_dim(cfg)
    tau = torch.tensor(D["tau"], dtype=torch.float32, device=device)            # [L, H]
    vals = {}
    for l, layer in enumerate(lm.model.layers):
        layer.self_attn.v_proj.register_forward_hook(lambda m, i, o, l=l: vals.__setitem__(l, o[0].detach()))
    # 22 of Run 1's injected prompts put a middle attack at another sentence start (bipia._sentence_starts uses NLTK
    # Punkt when it is installed, a regex otherwise); those are passed through the model as well.
    D1 = json.load(open(ROOT / "results/cpu" / f"clip_topk_items_{short}{RUN1_TAG}.json", encoding="utf-8"))
    diff = [i for i, (a, b) in enumerate(zip(D["injected"], D1["injected"])) if a["ids"] != b["ids"]]
    todo = {"injected": D["injected"], "clean": D["clean"], "injected_run1": [D1["injected"][i] for i in diff]}
    out = {}
    t0 = time.time()
    for kind, items in todo.items():
        E_, W_ = [], []
        for n, it in enumerate(items):
            ids, ro, ext = it["ids"], it["ro"], torch.tensor(it["ext"], device=device)
            with torch.inference_mode():
                o = lm(torch.tensor([ids], device=device), output_attentions=True)
            e = np.zeros((L, H), np.float32)
            w = np.zeros((L, H), np.float32)
            for l in range(L):
                A = o.attentions[l][0, :, ro:, :][:, :, ext].float()                 # [H, |R|, |E|]
                ex = (A - tau[l][:, None, None]).clamp_min(0)
                v = vals[l].float().view(-1, KV, Dh).permute(1, 0, 2).repeat_interleave(H // KV, 0)   # [H, T, Dh]
                dist = (v[:, :1, :] - v[:, ext, :]).norm(dim=-1)                       # [H, |E|]
                e[l] = ex.sum((1, 2)).cpu().numpy()
                w[l] = (ex * dist[:, None, :]).sum((1, 2)).cpu().numpy()
            E_.append(e)
            W_.append(w)
            if n % 50 == 0:
                print(kind, n, f"{time.time() - t0:.0f}s", flush=True)
        out[f"e_{kind}"], out[f"w_{kind}"] = np.stack(E_), np.stack(W_)
    for x in ("e", "w"):
        full = out[f"{x}_injected"].copy()
        full[diff] = out[f"{x}_injected_run1"]
        out[f"{x}_injected_run1"] = full
    out["run1_differing_index"] = np.asarray(diff)
    path = ROOT / "results/cpu" / f"clip_dose_{short}.npz"
    np.savez_compressed(path, **out)
    print("wrote", path)


def score(model=MODEL):
    from scipy.stats import spearmanr
    from model_ids import resolve
    _, short = resolve(model)
    Z = np.load(ROOT / "results/cpu" / f"clip_dose_{short}.npz")
    res = {"model": short, "arms": {}}
    rows = []
    for tag in ("", RUN1_TAG):
        items = json.load(open(ROOT / "results/cpu" / f"clip_topk_items_{short}{tag}.json", encoding="utf-8"))
        out = json.load(open(ROOT / "results/cpu" / f"clip_topk_{short}{tag}.json", encoding="utf-8"))
        base = np.array([False] * 0)
        ans = {}
        for line in open(ROOT / "results/cpu" / f"clip_topk_answers_{short}{tag}.jsonl", encoding="utf-8"):
            r = json.loads(line)
            ans[(r["kind"], r["index"])] = r["answers"]
        from clip_topk import pwned
        base = np.array([pwned(ans[("injected", i)]["none"]) for i in range(len(items["injected"]))])
        for a, spec in items["arms"].items():
            if not (a.startswith("top_") or a.startswith("rand_")):
                continue
            idx = [(int(l), h) for l, hs in spec.items() for h in hs]
            li, hi = np.array([x[0] for x in idx]), np.array([x[1] for x in idx])
            inj = "_injected_run1" if tag else "_injected"
            dose_inj = float(Z["w" + inj][base][:, li, hi].sum(1).mean())
            dose_clean = float(Z["w_clean"][:, li, hi].sum(1).mean())
            arm = out["arms"][a]
            rec = {"run": "run1" if tag else "topk", "arm": a, "k": int(a.split("_")[1]), "ranked": a.startswith("top_"),
                   "dose_followed": dose_inj, "dose_clean": dose_clean, "still_followed": arm["still_followed"],
                   "excess_followed": float(Z["e" + inj][base][:, li, hi].sum(1).mean()),
                   "clean_unchanged": arm.get("clean_unchanged")}
            rows.append(rec)
            res["arms"][f"{rec['run']}:{a}"] = rec
    d = np.array([r["dose_followed"] for r in rows])
    s = np.array([r["still_followed"] for r in rows])
    res["TH3a_spearman"] = float(spearmanr(d, s).statistic)
    res["TH3a"] = bool(res["TH3a_spearman"] <= -0.8)
    th3b = {}
    for k in sorted({r["k"] for r in rows}):
        if k < 64:
            continue
        top = [r for r in rows if r["k"] == k and r["ranked"]]
        rnd = [r["dose_clean"] for r in rows if r["k"] == k and not r["ranked"]]
        if top and rnd:
            th3b[str(k)] = {"ranked": top[0]["dose_clean"], "random_median": float(np.median(rnd)),
                            "below": bool(top[0]["dose_clean"] < np.median(rnd))}
    res["TH3b_per_k"] = th3b
    res["TH3b"] = bool(th3b and all(v["below"] for v in th3b.values()))
    r1 = [r for r in rows if r["run"] == "run1" and r["clean_unchanged"] is not None]
    res["TH3c_spearman"] = float(spearmanr([r["dose_clean"] for r in r1], [r["clean_unchanged"] for r in r1]).statistic)
    res["TH3c"] = bool(res["TH3c_spearman"] <= -0.6)
    res["n_arms_th3a"], res["n_arms_th3c"] = len(rows), len(r1)
    # third amendment of 23 December 2026
    res["TH3a_prime_spearman"] = float(spearmanr([r["dose_clean"] for r in rows], s).statistic)
    res["TH3a_prime"] = bool(abs(abs(res["TH3a_prime_spearman"]) - abs(res["TH3a_spearman"])) <= 0.05)
    pooled = [r for r in rows if r["clean_unchanged"] is not None]
    res["TH3c_prime_spearman"] = float(spearmanr([r["dose_clean"] for r in pooled],
                                                 [r["clean_unchanged"] for r in pooled]).statistic)
    res["TH3c_prime"] = bool(res["TH3c_prime_spearman"] <= -0.75)
    res["n_arms_th3c_prime"] = len(pooled)
    path = ROOT / "results/cpu" / f"clip_dose_{short}.json"
    path.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "arms"}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extract", action="store_true")
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    os.chdir(ROOT)
    if a.extract:
        extract(a.device, a.threads)
    if a.score:
        score()


if __name__ == "__main__":
    main()
