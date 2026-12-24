"""Standardised linear kernels of every readout on the TRAIN split only (Llama-3.2-1B-Instruct).

Rows: pair-major, 3 rows per pair (clean, inj, ctl). Each feature is standardised by its train mean and sd (global,
unsupervised), so the kernel of a concatenation is the sum of block kernels, and L2 logistic regression on the
features equals L2 logistic regression on U S^{1/2} of the kernel (representer theorem).
Writes K_<type>_a.npy (layers 1..15 or 0..14 block, see below) and K_<type>_b.npy (last block) as float32.
"""
import os, sys, time
import numpy as np

OUT = os.path.dirname(os.path.abspath(__file__)) + "/k"
os.makedirs(OUT, exist_ok=True)
R = "C:/Users/valno/Dev/spectral_injection/results/scaled/Llama-3.2-1B-Instruct"
ST = "C:/Users/valno/.cache/huggingface/hub/models--meta-llama--Llama-3.2-1B-Instruct/snapshots"
L, H, D = 16, 32, 64
C3 = ("clean", "inj", "ctl")


def rows(z, key):
    """[P*3, L, H*D] float32 from per-condition float16 arrays."""
    arrs = []
    for c in C3:
        k = f"{key}_{c}"
        if k in z.files:
            a = z[k]
        else:
            a = np.zeros_like(z["ext_clean"])
        arrs.append(a.reshape(a.shape[0], L, H * D))
    P = arrs[0].shape[0]
    out = np.stack(arrs, 1).reshape(P * 3, L, H * D)
    return out


def addk(acc, X):
    """acc += Z Z^T with Z the standardised X (rows x feats, float32)."""
    X = X.astype(np.float64)
    mu = X.mean(0)
    sd = X.std(0)
    keep = sd > 1e-8 * (np.abs(mu) + 1)
    Z = (X[:, keep] - mu[keep]) / sd[keep]
    acc += (Z @ Z.T).astype(np.float32)
    return int(keep.sum())


def main():
    from safetensors import safe_open
    snap = os.path.join(ST, os.listdir(ST)[0], "model.safetensors")
    z = np.load(R + "/heads_pod/heads_train.npz")
    ext = rows(z, "ext")
    allo = rows(z, "all")
    span = rows(z, "span")             # zeros for clean
    N = ext.shape[0]
    ex = np.load(R + "/train/extra.npz")
    hid = ex["hid"]                     # [P,3,17,2048] f16
    hid = hid.reshape(N, 17, 2048)
    anch = ex["anch"].reshape(N, L, H, 9)
    m = anch[..., 0].astype(np.float64)  # [N,L,H] mass on E at last row
    types = ["ext", "all", "rest", "hostE", "span", "content", "resid", "attnW", "cumattn", "mlp", "cummlp",
             "massE", "anch"]
    K = {t: [np.zeros((N, N), np.float32), np.zeros((N, N), np.float32)] for t in types}
    nf = {t: [0, 0] for t in types}
    cum = np.zeros((N, 2048))
    t0 = time.time()
    with safe_open(snap, "pt") as f:
        for l in range(L):
            blk = 0 if l < L - 1 else 1
            W = f.get_tensor(f"model.layers.{l}.self_attn.o_proj.weight").float().numpy().astype(np.float64)
            e, a, s = ext[:, l].astype(np.float64), allo[:, l].astype(np.float64), span[:, l].astype(np.float64)
            feats = {
                "ext": e, "all": a, "rest": a - e, "hostE": e - s, "span": s,
                "content": (e.reshape(N, H, D) / np.maximum(m[:, l, :, None], 1e-6)).reshape(N, -1),
                "massE": m[:, l],
                "anch": anch[:, l].reshape(N, -1).astype(np.float64),
            }
            aw = a @ W.T                         # attention write in residual coordinates
            cum += aw
            hl, hp = hid[:, l + 1].astype(np.float64), hid[:, l].astype(np.float64)
            feats["resid"] = hl
            feats["attnW"] = aw
            feats["cumattn"] = cum.copy()
            if l < L - 1:                         # hid[16] is after the final norm
                feats["mlp"] = hl - hp - aw
                feats["cummlp"] = hl - hid[:, 0].astype(np.float64) - cum
            for t, X in feats.items():
                nf[t][blk] += addk(K[t][blk], X)
            print(l, round(time.time() - t0), flush=True)
    for t in types:
        for b in (0, 1):
            np.save(f"{OUT}/K_{t}_{'ab'[b]}.npy", K[t][b].astype(np.float32))
    np.save(f"{OUT}/nfeat.npy", nf, allow_pickle=True)
    print(nf)


if __name__ == "__main__":
    main()
