"""Second pass on training prompts: redistribution rules (sink vs KL-proportional) and layer-level residual moves per arm."""
import os, sys, json, time
os.environ["OMP_NUM_THREADS"]="4"; os.environ["MKL_NUM_THREADS"]="4"
import numpy as np, torch
torch.set_num_threads(4)
B="C:/Users/valno/AppData/Local/Temp/claude/s/180210017476/scratchpad/theoryB/"
sys.path.insert(0,B)
from fwd import F,cfg,rot,W,rms,L,H,KV,Dh,D,apply_rotary_pos_emb
P=json.load(open(B+"train_prompts.json"))
I=json.load(open("C:/Users/valno/Dev/spectral_injection/results/cpu/clip_topk_items_Llama-3.2-1B-Instruct.json"))
tau=torch.tensor(np.asarray(I["tau"]),dtype=torch.float32)
arms={a:I["arms"][a] for a in ["top_64","top_128"]+[f"rand_64_{s}" for s in range(5)]+[f"rand_128_{s}" for s in range(5)]+["capture159","capture429"] if a in I["arms"]}
amask={a:np.zeros((L,H),bool) for a in arms}
for a,hl in arms.items():
    for l,hs in hl.items(): amask[a][int(l),hs]=True
prompts=P["O"]+P["R"]+P["C"]
emb=F.get_slice("model.embed_tokens.weight")
hs=[torch.stack([emb[int(i):int(i)+1][0].float() for i in p["ids"]]) for p in prompts]
NP=len(prompts)
rec={k:np.zeros((NP,L,H),np.float32) for k in ("dev_sink","dev_prop","dres_sink","dres_prop","nullnorm","ebar","orest_norm")}
arec={a:{k:np.zeros((NP,L),np.float32) for k in ("vec","tri","xnorm","vec_span")} for a in arms}
t0=time.time()
def kl_proj(AE_rowsE, Arow, ext, t):
    """exact KL projection of rows Arow [H,R,T] onto {A_j<=t (j in ext)} by water-filling; returns new rows."""
    A=Arow.clone(); capped=torch.zeros_like(A,dtype=torch.bool)
    extm=torch.zeros(A.shape[-1],dtype=torch.bool); extm[ext]=True
    for _ in range(20):
        over=(A>t+1e-12)&extm & ~capped
        if not over.any(): break
        capped|=over
        mcap=(Arow*capped).sum(-1,keepdim=True); ncap=capped.sum(-1,keepdim=True).float()
        c=(1-ncap*t)/(1-mcap).clamp_min(1e-9)
        A=torch.where(capped, t.expand_as(A) if t.dim()==A.dim() else t*torch.ones_like(A), Arow*c)
    return A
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
            s=(q@kr.transpose(1,2))/8.0+torch.triu(torch.full((T,T),float("-inf")),1)
            A=torch.softmax(s,-1); o=A@vr
            ro=p["ro"]; ext=torch.tensor(p["ext"]); sp=torch.tensor(p["span"],dtype=torch.long)
            AR=A[:,ro:,:]; t=tau[l][:,None,None]
            r=(AR[:,:,ext]-t).clamp_min(0); e=r.sum(-1)                       # [H,R]
            null=-torch.einsum("hre,hed->hrd",r,vr[:,ext])                     # null edit
            dsink=null+e[...,None]*vr[:,0][:,None,:]
            Aprop=kl_proj(None,AR,ext,t); dprop=(Aprop-AR)@vr                  # [H,R,Dh]
            rec["dev_sink"][n,l]=(dsink-null).norm(dim=-1).sum(1).numpy(); rec["dev_prop"][n,l]=(dprop-null).norm(dim=-1).sum(1).numpy()
            rec["nullnorm"][n,l]=null.norm(dim=-1).sum(1).numpy(); rec["ebar"][n,l]=e.sum(1).numpy()
            rest=AR.clone(); rest[:,:,ext]=torch.minimum(rest[:,:,ext],t.expand(-1,rest.shape[1],len(ext)))
            orest=(rest@vr)/rest.sum(-1,keepdim=True); rec["orest_norm"][n,l]=(e*orest.norm(dim=-1)).sum(1).numpy()
            Rs=torch.einsum("hkd,hrd->hrk",WOh,dsink); Rp=torch.einsum("hkd,hrd->hrk",WOh,dprop)
            rec["dres_sink"][n,l]=Rs.norm(dim=-1).sum(1).numpy(); rec["dres_prop"][n,l]=Rp.norm(dim=-1).sum(1).numpy()
            if len(sp):
                smask=torch.isin(ext,sp); rsp=r[:,:,smask]
                dsp=-torch.einsum("hre,hed->hrd",rsp,vr[:,ext[smask]])+rsp.sum(-1)[...,None]*vr[:,0][:,None,:]
                Rsp=torch.einsum("hkd,hrd->hrk",WOh,dsp)
            xr=x[ro:].norm(dim=-1).sum().item()
            for a,mk in amask.items():
                hm=torch.tensor(mk[l])
                if hm.any():
                    arec[a]["vec"][n,l]=Rs[hm].sum(0).norm(dim=-1).sum().item(); arec[a]["tri"][n,l]=Rs[hm].norm(dim=-1).sum().item()
                    if len(sp): arec[a]["vec_span"][n,l]=Rsp[hm].sum(0).norm(dim=-1).sum().item()
                arec[a]["xnorm"][n,l]=xr
            x=x+o.transpose(0,1).reshape(T,H*Dh)@wo.T
            x=x+(torch.nn.functional.silu(rms(x,g2)@wg.T)*(rms(x,g2)@wu.T))@wd.T
            hs[n]=x
    del wq,wk,wv,wo,wg,wu,wd
    print(f"layer {l} done {time.time()-t0:.0f}s",flush=True)
np.savez_compressed(B+"train_fwd2.npz",**rec)
import pickle; pickle.dump(arec,open(B+"train_fwd2_arms.pkl","wb"))
