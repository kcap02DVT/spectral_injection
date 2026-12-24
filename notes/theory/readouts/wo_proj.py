"""Whole head outputs restricted to the top-r right singular directions of each layer's W_O (head coordinates), and
the per-layer projection of W_O o scaled to unit singular values (whitened write). TRAIN only. Writes kernels."""
import os, time
import numpy as np
from safetensors import safe_open

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = HERE + "/k"
R = "C:/Users/valno/Dev/spectral_injection/results/scaled/Llama-3.2-1B-Instruct"
ST = "C:/Users/valno/.cache/huggingface/hub/models--meta-llama--Llama-3.2-1B-Instruct/snapshots"
snap = os.path.join(ST, os.listdir(ST)[0], "model.safetensors")
z = np.load(R + "/heads_pod/heads_train.npz")
allo = np.stack([z[f"all_{c}"].reshape(-1, 16, 2048) for c in ("clean", "inj", "ctl")], 1).reshape(-1, 16, 2048)
N = allo.shape[0]


def stdk(X):
    mu, sd = X.mean(0), X.std(0)
    keep = sd > 1e-8 * (np.abs(mu) + 1)
    Z = (X[:, keep] - mu[keep]) / sd[keep]
    return (Z @ Z.T).astype(np.float32)


K = {"top75": np.zeros((N, N), np.float32), "top50": np.zeros((N, N), np.float32),
     "bot25": np.zeros((N, N), np.float32), "rot": np.zeros((N, N), np.float32)}
t0 = time.time()
with safe_open(snap, "pt") as f:
    for l in range(16):
        W = f.get_tensor(f"model.layers.{l}.self_attn.o_proj.weight").float().numpy().astype(np.float64)
        U, s, Vt = np.linalg.svd(W)
        o = allo[:, l].astype(np.float64)
        c = o @ Vt.T                     # coordinates on right singular vectors (head space), descending s
        K["top75"] += stdk(c[:, :1536])
        K["top50"] += stdk(c[:, :1024])
        K["bot25"] += stdk(c[:, 1536:])
        K["rot"] += stdk(c)              # orthogonal rotation of head coordinates (same span, no singular-value scaling)
        print(l, round(time.time() - t0), flush=True)
for k, v in K.items():
    np.save(f"{OUT}/K_wo{k}_a.npy", v)
