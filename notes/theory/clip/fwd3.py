import os, sys, json, time
os.environ["OMP_NUM_THREADS"]="4"; os.environ["MKL_NUM_THREADS"]="4"
import numpy as np, torch
torch.set_num_threads(4)
B="C:/Users/valno/AppData/Local/Temp/claude/s/180210017476/scratchpad/theoryB/"
sys.path.insert(0,B)
from fwd import F,rot,W,rms,L,H,KV,Dh,D,apply_rotary_pos_emb
SP=json.load(open(B+"split_prompts.json"))
tau=torch.tensor(np.asarray(json.load(open("C:/Users/valno/Dev/spectral_injection/results/cpu/clip_detect_Llama-3.2-1B-Instruct.json"))["tau"]),dtype=torch.float32)
prompts=[x["O"] for x in SP]+[x["C"] for x in SP]
emb=F.get_slice("model.embed_tokens.weight")
hs=[torch.stack([emb[int(i):int(i)+1][0].float() for i in p["ids"]]) for p in prompts]
NP=len(prompts); cls=("S","Hl","Hg")
rec={f"{k}_{c}":np.zeros((NP,L,H),np.float32) for k in ("ex","mass","dres") for c in cls}
t0=time.time()
for l in range(L):
    pre=f"model.layers.{l}."
    wq,wk,wv,wo=W(pre+"self_attn.q_proj.weight"),W(pre+"self_attn.k_proj.weight"),W(pre+"self_attn.v_proj.weight"),W(pre+"self_attn.o_proj.weight")
    g1,g2=W(pre+"input_layernorm.weight"),W(pre+"post_attention_layernorm.weight")
    wg,wu,wd=W(pre+"mlp.gate_proj.weight"),W(pre+"mlp.up_proj.weight"),W(pre+"mlp.down_proj.weight")
    WOh=wo.view(D,H,Dh).permute(1,0,2)
    for n,p in enumerate(prompts):
        x=hs[n]; T=x.shape[0]
        with torch.no_grad():
            xn=rms(x,g1)
            q=(xn@wq.T).view(T,H,Dh).transpose(0,1)[None]; k=(xn@wk.T).view(T,KV,Dh).transpose(0,1)[None]; v=(xn@wv.T).view(T,KV,Dh).transpose(0,1)
            cos,sin=rot(x[None],torch.arange(T)[None]); q,k=apply_rotary_pos_emb(q,k,cos,sin); q,k=q[0],k[0]
            kr=k.repeat_interleave(H//KV,0); vr=v.repeat_interleave(H//KV,0)
            A=torch.softmax((q@kr.transpose(1,2))/8.0+torch.triu(torch.full((T,T),float("-inf")),1),-1); o=A@vr
            AR=A[:,p["ro"]:,:]; t=tau[l][:,None,None]; v0=vr[:,0]
            for c in cls:
                idx=torch.tensor(p[c],dtype=torch.long)
                if len(idx)==0: continue
                Ac=AR[:,:,idx]; r=(Ac-t).clamp_min(0)
                rec[f"ex_{c}"][n,l]=r.sum((1,2)).numpy(); rec[f"mass_{c}"][n,l]=Ac.sum((1,2)).numpy()
                dO=torch.einsum("hre,hed->hrd",r,v0[:,None,:]-vr[:,idx])
                rec[f"dres_{c}"][n,l]=torch.einsum("hkd,hrd->hrk",WOh,dO).norm(dim=-1).sum(1).numpy()
            x=x+o.transpose(0,1).reshape(T,H*Dh)@wo.T
            x=x+(torch.nn.functional.silu(rms(x,g2)@wg.T)*(rms(x,g2)@wu.T))@wd.T
            hs[n]=x
    del wq,wk,wv,wo,wg,wu,wd
    print(f"layer {l} done {time.time()-t0:.0f}s",flush=True)
np.savez_compressed(B+"train_fwd3.npz",**rec)
