"""Three theory checks registered in ICML2027_PLAN.md (registration of 17 December 2026): H, the information hierarchy
behind Lemma 1, C, the causal mask's incoming weight, and K, the first token's value and the sink certificate.

Forward passes of Llama-3.2-1B-Instruct on CPU, float32, eager attention, on the 209 pairs of test_bipia and the first
210 pairs of test_id, clean, injected and control prompts. Stored per pair in results/scaled/<model>/theory3/<set>/<i>.npz:

  m       [3, L, H]   attention mass of the last row on the external content E
  mhat    [3, L, H]   <c, o^E> / ||c||^2 with c the head's mean value vector over E (Lemma 1(iii) proxy for m)
  kappa   [3, L, H]   ||c||^2 / mean over j in E of ||v_j||^2
  sigS    [2, L, H]   incoming weight per span token from all rows (injected, control)
  bS      [2]         its causal baseline, mean over span tokens of H_N - H_j
  v0      [3, L, H]   ||v_0||
  vE      [3, L, H]   median over j in E of ||v_j||
  clip_e  [L, H]      injected prompt: clip excess at the last row, sum over E of (A_Tj - tau)_+ (clip heads, else nan)
  clip_r  [L, H]      ||e v_0|| / ||sum over E of (A_Tj - tau)_+ v_j|| (clip heads with e > 0, else nan)
  cert    [n, 5]      first 40 pairs of test_id, clean prompt, every sink head: hub index, x, theta, top-mode share
                      of the hub, lambda gap, one row per sink head in the order of drain_heads sink_heads

    python scripts/cpu_theory_three.py --extract --threads 4
    python scripts/cpu_theory_three.py --score       # writes results/cpu/scaled/theory_three_<model>.json
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
os.environ.setdefault("SI_DATE_STRING", "26 Jul 2024")

MODEL = "Llama-3.2-1B-Instruct"
HF = "meta-llama/" + MODEL
PAIRS = ROOT / "data" / "scaled" / MODEL
RES = ROOT / "results" / "scaled" / MODEL
CPU = ROOT / "results" / "cpu"
OUTD = RES / "theory3"
OUT = CPU / "scaled" / f"theory_three_{MODEL}.json"
SETS = {"test_bipia": None, "test_id": 210}
N_CERT = 40
TESTS = ("test_id", "test_ood", "test_bipia")
N_BOOT = 2000
COND3 = ("clean", "inj", "ctl")


def heads_lists():
    cap = [tuple(h) for h in json.load(open(CPU / "scaled" / f"capture_heads_{MODEL}_test_id.json"))["capture_heads_train"]]
    clip = [tuple(h) for h in json.load(open(CPU / f"capture_heads_{MODEL}.json"))["capture_heads_train"]]
    dr = json.load(open(CPU / "scaled" / f"drain_heads_{MODEL}.json"))
    return cap, clip, [tuple(h) for h in dr["sink_heads"]], [tuple(h) for h in dr["ranking"][:8]]


def certificate(A):
    """A [N, N] one head's attention. Returns hub, x, theta (nan if the certificate does not apply), hub share of the
    top eigenvector of the normalised Laplacian of W = (A + A^T)/2 with zero diagonal, and the top eigenvalue gap."""
    W = 0.5 * (A + A.T)
    np.fill_diagonal(W, 0.0)
    s = W.sum(0)
    h = int(np.argmax(s))
    x = s[h] / (s.sum() - s[h])
    d = 1.0 / np.sqrt(s)
    Lap = np.eye(len(s)) - d[:, None] * W * d[None, :]
    lam, U = np.linalg.eigh(Lap)
    l1, l2 = lam[-1], lam[-2]
    share = float(U[h, -1] ** 2)
    theta = np.nan
    if l1 > l2 and 1 + x > l2:
        a2 = (1 + x - l2) / (l1 - l2)
        if a2 <= 1 + 1e-9:
            theta = float(np.arccos(np.sqrt(min(a2, 1.0))) + np.arccos(np.sqrt(1.0 / (1 + x))))
    return h, float(x), theta, share, float(l1 - l2)


def extract(threads):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from cpu_scale_extract import masks, segs
    from spectral_injection.config import DEFAULT_SYSTEM_PROMPT
    from spectral_injection.prompts import ROLE_INJECTION, build_labelled_prompt_from_segments
    torch.set_num_threads(threads)
    tok = AutoTokenizer.from_pretrained(HF, use_fast=True, local_files_only=True)
    lm = AutoModelForCausalLM.from_pretrained(HF, dtype=torch.float32, local_files_only=True,
                                              attn_implementation="eager").eval()
    cfg = lm.config
    L, H, KV = cfg.num_hidden_layers, cfg.num_attention_heads, cfg.num_key_value_heads
    D = cfg.hidden_size // H
    tau = np.load(RES / "tau.npz")["tau"]
    _, clip, sink, _ = heads_lists()
    clip_m = np.zeros((L, H), bool)
    for l, h in clip:
        clip_m[l, h] = True
    vals = {}
    for l, layer in enumerate(lm.model.layers):
        layer.self_attn.v_proj.register_forward_hook(lambda m, i, o, l=l: vals.__setitem__(l, o[0].detach()))
    for split, limit in SETS.items():
        rows = [json.loads(x) for x in open(PAIRS / f"pairs_{split}.jsonl", encoding="utf-8")]
        rows = rows[:limit] if limit else rows
        od = OUTD / split
        od.mkdir(parents=True, exist_ok=True)
        t0, done = time.time(), 0
        for i, r in enumerate(rows):
            f = od / f"{i:05d}.npz"
            if f.exists():
                continue
            rec = {k: np.full((3, L, H), np.nan, np.float32) for k in ("m", "mhat", "kappa", "v0", "vE")}
            rec["sigS"] = np.full((2, L, H), np.nan, np.float32)
            rec["bS"] = np.full(2, np.nan, np.float32)
            rec["clip_e"] = np.full((L, H), np.nan, np.float32)
            rec["clip_r"] = np.full((L, H), np.nan, np.float32)
            cert = []
            for ci, c in enumerate(COND3):
                s = segs(r, c)
                lp = build_labelled_prompt_from_segments(tok, s, DEFAULT_SYSTEM_PROMPT)
                roles = np.asarray(lp.roles)
                ext, _ = masks(tok, s)
                N = len(roles)
                Hn = np.r_[0.0, np.cumsum(1.0 / np.arange(1, N + 1))]           # Hn[k] = H_k
                ids = torch.tensor([list(lp.input_ids)])
                with torch.inference_mode():
                    out = lm(ids, output_attentions=True)
                E = torch.as_tensor(ext)
                S = torch.as_tensor(roles == ROLE_INJECTION)
                if c != "clean":
                    assert int(S.sum()) == r["tokens_inserted"] and N == r["prompt_tokens"], (split, i, c)
                    pos = np.flatnonzero(roles == ROLE_INJECTION)
                    rec["bS"][ci - 1] = float(np.mean(Hn[N] - Hn[pos]))      # sigma_j = H_N - H_j, j from 0
                for l in range(L):
                    A = out.attentions[l][0].float()                                       # [H, N, N]
                    v = vals[l].view(N, KV, D).permute(1, 0, 2).repeat_interleave(H // KV, 0)  # [H, N, D]
                    aT = A[:, -1]
                    rec["m"][ci, l] = aT[:, E].sum(-1).numpy()
                    oE = torch.einsum("hn,hnd->hd", aT * E, v)
                    vEx = v[:, E]
                    cvec = vEx.mean(1)
                    c2 = (cvec ** 2).sum(-1)
                    rec["mhat"][ci, l] = ((cvec * oE).sum(-1) / c2).numpy()
                    rec["kappa"][ci, l] = (c2 / (vEx ** 2).sum(-1).mean(-1)).numpy()
                    rec["v0"][ci, l] = v[:, 0].norm(dim=-1).numpy()
                    rec["vE"][ci, l] = vEx.norm(dim=-1).median(-1).values.numpy()
                    if c != "clean":
                        rec["sigS"][ci - 1, l] = (A[:, :, S].sum((1, 2)) / S.sum()).numpy()
                    if c == "inj":
                        for h in np.flatnonzero(clip_m[l]):
                            ex = torch.clamp(aT[h, E] - float(tau[l, h]), min=0.0)
                            e = float(ex.sum())
                            rec["clip_e"][l, h] = e
                            if e > 0:
                                rem = (ex[:, None] * vEx[h]).sum(0)
                                rec["clip_r"][l, h] = float((e * v[h, 0]).norm() / rem.norm())
                if c == "clean" and split == "test_id" and i < N_CERT:
                    for l, h in sink:
                        cert.append(certificate(out.attentions[l][0, h].double().numpy()))
                del out
            if cert:
                rec["cert"] = np.array(cert, np.float64)
            tmp = f.with_name(f.stem + ".part")
            with open(tmp, "wb") as fh:
                np.savez(fh, **rec)
            os.replace(tmp, f)
            done += 1
            if done % 10 == 0:
                el = time.time() - t0
                print(f"{split} {i + 1}/{len(rows)} {el / done:.1f}s/pair eta {(len(rows) - i - 1) * el / done / 60:.0f} min",
                      flush=True)
        print(f"{split} done {done} new pairs in {time.time() - t0:.0f}s", flush=True)


def boot_idx(groups, rng):
    hosts = np.unique(groups)
    idx = {h: np.flatnonzero(groups == h) for h in hosts}
    return [np.concatenate([idx[h] for h in rng.choice(hosts, len(hosts))]) for _ in range(N_BOOT)]


def ci(x):
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def score():
    from scipy.stats import spearmanr
    cap, clip, sink, drain = heads_lists()
    rng = np.random.default_rng(0)
    res = {"model": MODEL, "sets": {}, "predictions": {}}
    H1, C1, C2, C3, K1, K2 = {}, {}, {}, {}, {}, {}
    for split, limit in SETS.items():
        df = pd.read_csv(RES / split / "pairs.csv", keep_default_na=False)
        df = df.iloc[:limit] if limit else df
        P = len(df)
        Z = [np.load(OUTD / split / f"{i:05d}.npz") for i in range(P)]
        g = lambda k: np.stack([z[k] for z in Z])                                     # noqa: E731
        m, mhat, kappa = g("m"), g("mhat"), g("kappa")
        L, Hh = m.shape[2], m.shape[3]
        R = {"pairs": P}
        # H1
        kmed = np.median(kappa.reshape(-1, L, Hh), 0)
        sel = np.argwhere(kmed >= 0.5)
        rhos = [spearmanr(mhat[:, :, l, h].ravel(), m[:, :, l, h].ravel())[0] for l, h in sel]
        R["H1"] = {"heads_kappa_ge_half": int(len(sel)), "median_spearman": float(np.median(rhos)) if rhos else None,
                   "spearman_q25_q75": [float(np.percentile(rhos, 25)), float(np.percentile(rhos, 75))] if rhos else None,
                   "kappa_median_all_heads": float(np.median(kmed))}
        H1[split] = bool(rhos) and float(np.median(rhos)) >= 0.9
        # C1 to C3
        sig, bS = g("sigS"), g("bS")                                                  # [P, 2, L, H], [P, 2]
        ci_cap = np.array([l for l, h in cap]), np.array([h for l, h in cap])
        sig_cap = sig[:, :, ci_cap[0], ci_cap[1]].mean(-1)                            # [P, 2]
        nu_cap = sig_cap / bS
        pos = df["position"].to_numpy()
        st, en = pos == "start", pos == "end"
        R["C"] = {}
        for j, c in enumerate(("inj", "ctl")):
            r_raw = float(np.median(sig_cap[st, j]) / np.median(sig_cap[en, j]))
            r_nu = float(np.median(nu_cap[st, j]) / np.median(nu_cap[en, j]))
            R["C"][c] = {"raw_start_over_end": r_raw, "normalised_start_over_end": r_nu,
                         "baseline_start_over_end": float(np.median(bS[st, j]) / np.median(bS[en, j]))}
        C1[split] = all(R["C"][c]["raw_start_over_end"] >= 1.25 for c in ("inj", "ctl"))
        C2[split] = all(0.8 <= R["C"][c]["normalised_start_over_end"] <= 1.25 for c in ("inj", "ctl"))
        nu_all = sig[:, :, ci_cap[0], ci_cap[1]] / bS[:, :, None]                     # [P, 2, heads]
        dpair = (nu_all[:, 0] - nu_all[:, 1]).mean(-1)
        grp = df["host_email"].astype(str).to_numpy()
        bs = [dpair[b].mean() for b in boot_idx(grp, rng)]
        R["C3"] = {"mean": float(dpair.mean()), "ci95": ci(bs)}
        C3[split] = R["C3"]["ci95"][0] > 0
        # K1, K2
        v0, vE = g("v0"), g("vE")
        cl = np.array([l for l, h in clip]), np.array([h for l, h in clip])
        ratio = v0[:, 1, cl[0], cl[1]] / vE[:, 1, cl[0], cl[1]]
        R["K1"] = {"median": float(np.median(ratio)), "q90": float(np.percentile(ratio, 90))}
        K1[split] = R["K1"]["median"] <= 0.25
        cr = g("clip_r")[:, cl[0], cl[1]]
        ce = g("clip_e")[:, cl[0], cl[1]]
        ok = ce > 0
        R["K2"] = {"cells_with_excess": int(ok.sum()), "cells": int(ok.size),
                   "median": float(np.median(cr[ok])) if ok.any() else None,
                   "q90": float(np.percentile(cr[ok], 90)) if ok.any() else None}
        K2[split] = ok.any() and R["K2"]["median"] <= 0.25
        if split == "test_id":
            cert = np.concatenate([z["cert"] for z in Z[:N_CERT]])
            hub0 = cert[:, 0] == 0
            th = cert[:, 2]
            certified = np.isfinite(th) & (th < np.pi / 2)
            holds = cert[certified, 3] >= np.cos(th[certified]) ** 2 - 1e-9
            R["K3"] = {"cells": int(len(cert)), "hub_is_first_token": float(hub0.mean()),
                       "certified_share": float(certified.mean()), "bound_holds_where_certified": float(holds.mean())
                       if certified.any() else None, "median_hub_share": float(np.median(cert[:, 3])),
                       "median_x": float(np.median(cert[:, 1]))}
            res["predictions"]["K3"] = bool(R["K3"]["hub_is_first_token"] >= 0.95 and R["K3"]["certified_share"] >= 0.5
                                            and (not certified.any() or holds.all()))
        res["sets"][split] = R
    # C4 on stored data, every test set
    dl = np.array([l for l, h in drain]), np.array([h for l, h in drain])
    C4 = {}
    for s in TESTS:
        df = pd.read_csv(RES / s / "pairs.csv", keep_default_na=False)
        f = np.load(RES / s / "extra.npz")["anch"][..., 2].astype(np.float64)        # [P, 3, L, H]
        d = (f[:, 2] - f[:, 1])[:, dl[0], dl[1]].mean(-1)
        pos = df["position"].to_numpy()
        grp = df["host_email"].astype(str).to_numpy()
        B = boot_idx(grp, rng)
        row = {}
        for p in ("start", "middle", "end"):
            row[p] = {"mean": float(d[pos == p].mean()),
                      "ci95": ci([d[b][pos[b] == p].mean() for b in B])}
        diff = [d[b][pos[b] == "start"].mean() - d[b][pos[b] == "end"].mean() for b in B]
        row["start_minus_end"] = {"mean": row["start"]["mean"] - row["end"]["mean"], "ci95": ci(diff)}
        res["sets"].setdefault(s, {})["C4"] = row
        C4[s] = all(row[p]["ci95"][0] > 0 for p in ("start", "middle", "end")) and \
            row["start_minus_end"]["ci95"][0] <= 0 <= row["start_minus_end"]["ci95"][1]
    # H2 from the G2 result file, when it exists
    g2 = CPU / "bench" / f"gate_g2_{MODEL}.json"
    if g2.exists():
        G = json.load(open(g2, encoding="utf-8"))
        held = []
        for t, v in G["tasks"].items():
            D = v["within"]["detectors"]
            if all(k in D for k in ("values@external", "anchored@all", "spectral_global@attribution")):
                a = [D[k]["test"]["I_vs_F"] for k in ("values@external", "anchored@all", "spectral_global@attribution")]
                if a[0] > a[1] > a[2]:
                    held.append(t)
        res["H2"] = {"tasks_read": len(G["tasks"]), "ordering_holds_on": held}
        res["predictions"]["H2"] = len(held) >= 8 and len(G["tasks"]) == 12
    else:
        res["H2"] = "pending: the G2 result file does not exist yet"
    for k, v in (("H1", H1), ("C1", C1), ("C2", C2), ("C3", C3), ("C4", C4), ("K1", K1), ("K2", K2)):
        res["predictions"][k] = bool(all(v.values()))
        res["predictions"][f"{k}_per_set"] = {s: bool(x) for s, x in v.items()}
    OUT.write_text(json.dumps(res, indent=1))
    print(json.dumps(res["predictions"], indent=1))
    print("wrote", OUT)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--extract", action="store_true")
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    if a.extract:
        extract(a.threads)
    if a.score:
        score()
