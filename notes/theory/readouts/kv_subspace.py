"""Weight-level check of a quantitative Lemma 1: per layer of Llama-3.2-1B-Instruct, how much of the value map acts on
directions of the (normed) token state that no key of the layer sees.

u = input after the layer's RMSNorm (gain included). keys k = W_K u (8 KV heads x 64), values v = W_V u.
ker(W_K) has dim >= 2048 - 512. Report: dim, the rank of W_V restricted to ker(W_K), the share of W_V's Frobenius
energy on ker(W_K) (random baseline 1536/2048 = 0.75), the smallest singular value of W_V P_ker over W_V's.
Per group g: W_V^g on ker(W_K^g) (baseline 1984/2048).
"""
import os, json
import numpy as np
from safetensors import safe_open

ST = "C:/Users/valno/.cache/huggingface/hub/models--meta-llama--Llama-3.2-1B-Instruct/snapshots"
snap = os.path.join(ST, os.listdir(ST)[0], "model.safetensors")
out = []
with safe_open(snap, "pt") as f:
    for l in range(16):
        WK = f.get_tensor(f"model.layers.{l}.self_attn.k_proj.weight").float().numpy().astype(np.float64)
        WV = f.get_tensor(f"model.layers.{l}.self_attn.v_proj.weight").float().numpy().astype(np.float64)
        # orthonormal basis of row space of WK
        Uk, sk, Vkt = np.linalg.svd(WK, full_matrices=True)
        r = int((sk > sk.max() * 1e-6).sum())
        Nk = Vkt[r:].T                          # 2048 x (2048 - r) basis of ker
        WVk = WV @ Nk
        sv = np.linalg.svd(WVk, compute_uv=False)
        svv = np.linalg.svd(WV, compute_uv=False)
        share = float((WVk ** 2).sum() / (WV ** 2).sum())
        grp = []
        for g in range(8):
            wk, wv = WK[64 * g:64 * (g + 1)], WV[64 * g:64 * (g + 1)]
            _, s_, vt = np.linalg.svd(wk, full_matrices=True)
            rr = int((s_ > s_.max() * 1e-6).sum())
            grp.append(float(((wv @ vt[rr:].T) ** 2).sum() / (wv ** 2).sum()))
        rec = {"layer": l, "rank_WK": r, "dim_ker": 2048 - r, "rank_WV_on_ker": int((sv > svv.max() * 1e-6).sum()),
               "energy_share_on_ker": round(share, 4), "baseline": round((2048 - r) / 2048, 4),
               "min_sv_ratio": round(float(sv.min() / svv.max()), 4),
               "group_share_median": round(float(np.median(grp)), 4)}
        print(rec, flush=True)
        out.append(rec)
json.dump(out, open(os.path.dirname(os.path.abspath(__file__)) + "/res/kv_subspace.json", "w"), indent=1)
