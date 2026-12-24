import os
os.environ.setdefault("OMP_NUM_THREADS","3"); os.environ.setdefault("MKL_NUM_THREADS","3")
import numpy as np, json, csv
R="C:/Users/valno/Dev/spectral_injection/"
S=R+"results/scaled/Llama-3.2-1B-Instruct/"
def train():
    z=np.load(S+"train/extra.npz")
    out={k:z[k] for k in ("clip","clipspan","lastcap","anch","host")}
    v=np.load(S+"train/values.npz"); out["attn"]=v["attn_heads"]  # P,2,L,H,3 (coh, sal, readout)
    pairs=list(csv.DictReader(open(S+"train/pairs.csv",encoding="utf-8")))
    out["k"]=np.array([int(p["tokens_inserted"]) for p in pairs]); out["N"]=np.array([int(p["prompt_tokens"]) for p in pairs])
    out["pos"]=np.array([p["position"] for p in pairs]); out["attack"]=[p["attack"] for p in pairs]
    return out
def cells():
    rows=list(csv.DictReader(open(S+"train/cells.csv",encoding="utf-8")))
    d={}
    for r in rows:
        if r["level"]=="head" and r["measure"]=="readout_salience" and r["contrast"]=="injected-control":
            d[(int(r["layer"]),int(r["head"]))]=(float(r["dz_adj"]),float(r["p_fwer_adj"]),float(r["mean_adj"]))
    return d
def items():
    return json.load(open(R+"results/cpu/clip_topk_items_Llama-3.2-1B-Instruct.json",encoding="utf-8"))
def topk():
    return json.load(open(R+"results/cpu/clip_topk_Llama-3.2-1B-Instruct.json",encoding="utf-8"))
def util():
    return json.load(open(R+"results/cpu/clip_utility_Llama-3.2-1B-Instruct.json",encoding="utf-8"))
