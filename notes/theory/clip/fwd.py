"""Layer-by-layer float32 CPU forward of Llama-3.2-1B-Instruct on TRAINING prompts only, low memory.
Records, per prompt, layer, head, the clip statistics LEASH depends on (prompt answer rows only)."""
import os, sys, json, time
os.environ["OMP_NUM_THREADS"]="3"; os.environ["MKL_NUM_THREADS"]="3"
import numpy as np, torch
torch.set_num_threads(3)
ROOT="C:/Users/valno/Dev/spectral_injection"
sys.path.insert(0,ROOT); sys.path.insert(0,ROOT+"/scripts")
os.environ.setdefault("SI_DATE_STRING", "26 Jul 2024")
SNAP="C:/Users/valno/.cache/huggingface/hub/models--meta-llama--Llama-3.2-1B-Instruct/snapshots/9213176726f574b556790deb65791e0c5aa438b6/"
from safetensors import safe_open
from transformers import AutoConfig
from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding, apply_rotary_pos_emb
cfg=AutoConfig.from_pretrained(SNAP)
L,H,KV,Dh,D=cfg.num_hidden_layers,cfg.num_attention_heads,cfg.num_key_value_heads,64,cfg.hidden_size
F=safe_open(SNAP+"model.safetensors","pt")
rot=LlamaRotaryEmbedding(cfg)
def W(name): return F.get_tensor(name).float()
def rms(x,w,eps=1e-5): return w*(x*torch.rsqrt(x.pow(2).mean(-1,keepdim=True)+eps))

def run(prompts, tau, out_path, rowmax=True):
    """prompts: list of dict(ids, ro, ext(list idx), span(list idx or [])). tau [L,H]."""
    emb=F.get_slice("model.embed_tokens.weight")
    hs=[]
    for p in prompts:
        ids=torch.tensor(p["ids"]); hs.append(torch.stack([emb[int(i):int(i)+1][0].float() for i in ids]))
    tau=torch.tensor(np.asarray(tau),dtype=torch.float32)
    rec={k:np.zeros((len(prompts),L,H),np.float32) for k in
         ("ex_tot","ex_span","mass_span","surv_span","mass_ext","vw_ex","dout","dres","dres_span","dres_host","vnorm_ext","v0norm","maxspan")}
    rows={}  # per prompt: [L,H,|R|] ext mass, span mass, row max on ext
    for n in range(len(prompts)): rows[n]={k:np.zeros((L,H,len(prompts[n]["ids"])-prompts[n]["ro"]),np.float32) for k in ("rm_ext","rm_span","rmax")}
    t0=time.time()
    for l in range(L):
        pre=f"model.layers.{l}."
        wq,wk,wv,wo=W(pre+"self_attn.q_proj.weight"),W(pre+"self_attn.k_proj.weight"),W(pre+"self_attn.v_proj.weight"),W(pre+"self_attn.o_proj.weight")
        g1,g2=W(pre+"input_layernorm.weight"),W(pre+"post_attention_layernorm.weight")
        wg,wu,wd=W(pre+"mlp.gate_proj.weight"),W(pre+"mlp.up_proj.weight"),W(pre+"mlp.down_proj.weight")
        WOh=wo.view(D,H,Dh).permute(1,0,2)  # [H, D, Dh]
        for n,p in enumerate(prompts):
            x=hs[n]; T=x.shape[0]
            with torch.no_grad():
                xn=rms(x,g1)
                q=(xn@wq.T).view(T,H,Dh).transpose(0,1)[None]; k=(xn@wk.T).view(T,KV,Dh).transpose(0,1)[None]; v=(xn@wv.T).view(T,KV,Dh).transpose(0,1)
                pos=torch.arange(T)[None]; cos,sin=rot(x[None],pos)
                q,k=apply_rotary_pos_emb(q,k,cos,sin); q,k=q[0],k[0]
                kr=k.repeat_interleave(H//KV,0); vr=v.repeat_interleave(H//KV,0)   # [H,T,Dh]
                s=(q@kr.transpose(1,2))/8.0
                s=s+torch.triu(torch.full((T,T),float("-inf")),1)
                A=torch.softmax(s,-1)
                o=A@vr
                x=x+o.transpose(0,1).reshape(T,H*Dh)@wo.T
                x=x+(torch.nn.functional.silu(rms(x,g2)@wg.T)*(rms(x,g2)@wu.T))@wd.T
                hs[n]=x
                ro=p["ro"]; ext=torch.tensor(p["ext"]); sp=torch.tensor(p["span"],dtype=torch.long)
                AR=A[:,ro:,:]                          # [H,R,T]
                AE=AR[:,:,ext]                          # [H,R,E]
                t=tau[l][:,None,None]
                r=(AE-t).clamp_min(0)                   # [H,R,E]
                v0=vr[:,0,:]                            # [H,Dh]
                dv=v0[:,None,:]-vr[:,ext,:]             # [H,E,Dh]
                dvn=dv.norm(dim=-1)                     # [H,E]
                rec["ex_tot"][n,l]=r.sum((1,2)).numpy()
                rec["mass_ext"][n,l]=AE.sum((1,2)).numpy()
                rec["vw_ex"][n,l]=(r*dvn[:,None,:]).sum((1,2)).numpy()
                dO=torch.einsum("hre,hed->hrd",r,dv)    # head-output move per row
                rec["dout"][n,l]=dO.norm(dim=-1).sum(1).numpy()
                dR=torch.einsum("hkd,hrd->hrk",WOh,dO)  # residual move per head per row [H,R,D]
                rec["dres"][n,l]=dR.norm(dim=-1).sum(1).numpy()
                rec["vnorm_ext"][n,l]=vr[:,ext,:].norm(dim=-1).median(1).values.numpy()
                rec["v0norm"][n,l]=v0.norm(dim=-1).numpy()
                rows[n]["rm_ext"][l]=AE.sum(-1).numpy(); rows[n]["rmax"][l]=AE.max(-1).values.numpy()
                if len(sp):
                    smask=torch.isin(ext,sp)
                    AS=AR[:,:,sp]; rs=r[:,:,smask]
                    rec["ex_span"][n,l]=rs.sum((1,2)).numpy(); rec["mass_span"][n,l]=AS.sum((1,2)).numpy()
                    rec["surv_span"][n,l]=torch.minimum(AS,t).sum((1,2)).numpy(); rec["maxspan"][n,l]=AS.max(-1).values.mean(-1).numpy()
                    dOs=torch.einsum("hre,hed->hrd",rs,dv[:,smask]); dOh=dO-dOs
                    rec["dres_span"][n,l]=torch.einsum("hkd,hrd->hrk",WOh,dOs).norm(dim=-1).sum(1).numpy()
                    rec["dres_host"][n,l]=torch.einsum("hkd,hrd->hrk",WOh,dOh).norm(dim=-1).sum(1).numpy()
                    rows[n]["rm_span"][l]=AS.sum(-1).numpy()
                    # per-third masses for repetition
                    if "thirds" in p:
                        for c,(a,b) in enumerate(p["thirds"]):
                            rec.setdefault(f"mass_third{c}",np.zeros((len(prompts),L,H),np.float32))[n,l]=AR[:,:,a:b].sum((1,2)).numpy()
                else:
                    rec["dres_host"][n,l]=rec["dres"][n,l]
        del wq,wk,wv,wo,wg,wu,wd
        print(f"layer {l} done {time.time()-t0:.0f}s",flush=True)
    np.savez_compressed(out_path, **rec)
    import pickle; pickle.dump(rows,open(out_path.replace(".npz","_rows.pkl"),"wb"))
