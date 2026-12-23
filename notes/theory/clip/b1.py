from load import *
import pickle, pandas as pd
from scipy.stats import spearmanr
B="C:/Users/valno/AppData/Local/Temp/claude/s/180210017476/scratchpad/theoryB/"
z=dict(np.load(B+"train_fwd.npz")); rows=pickle.load(open(B+"train_fwd_rows.pkl","rb"))
P=json.load(open(B+"train_prompts.json")); nO,nR,nC=len(P["O"]),len(P["R"]),len(P["C"])
O=slice(0,nO); Rr=slice(nO,nO+nR); C=slice(nO+nR,nO+nR+nC)
I=items(); K=topk()["arms"]; U=util()["arms"]; tau=np.array(I["tau"])
top=[tuple(x) for x in I["top_order"]]
def mk(hs):
    m=np.zeros((16,32),bool)
    for l,h in hs: m[l,h]=True
    return m
arms={f"top_{k}":mk(top[:k]) for k in (16,32,64,128,159,192,256)}
for a,hl in I["arms"].items():
    if a.startswith("rand") or a.startswith("capture") or a.startswith("all"): arms[a]=mk([(int(l),h) for l,v in hl.items() for h in v])
def dose(key,sl,m): return z[key][sl][:,m].sum(1).mean()
print("== 1. doses on training prompts (generation tau), O=injected original, C=clean ==")
res=[]
for a,m in arms.items():
    r=dict(arm=a,k=m.sum())
    for key in ("ex_tot","vw_ex","dres","ex_span","dres_span","dres_host"):
        r[key+"_O"]=dose(key,O,m); r[key+"_C"]=dose(key,C,m)
    r.update(still=K.get(a,{}).get("still_followed",np.nan),unch=K.get(a,{}).get("clean_unchanged",np.nan),cc=K.get(a,{}).get("n_clean_correct",np.nan),task=U.get(a,{}).get("inj_task_correct",np.nan))
    res.append(r)
df=pd.DataFrame(res); pd.set_option("display.width",250)
for k in (64,128):
    t=df[df.arm==f"top_{k}"].iloc[0]; rr=df[df.arm.str.startswith(f"rand_{k}_")]
    for key in ("ex_tot_C","vw_ex_C","dres_C","ex_span_O","dres_span_O","dres_host_O"):
        print(f" k={k} {key}: top {t[key]:.2f} rand median {rr[key].median():.2f} min {rr[key].min():.2f} max {rr[key].max():.2f}")
    print(f" k={k} residual move per unit clean excess (dres_C/ex_tot_C): top {t.dres_C/t.ex_tot_C:.2f} rand median {(rr.dres_C/rr.ex_tot_C).median():.2f}")
ra=df[(df.arm.str.startswith("top_")&df.k.isin([16,32,64,128]))|df.arm.str.startswith("rand")]
for key in ("ex_tot_O","vw_ex_O","dres_O","ex_span_O","dres_span_O","dres_host_O","ex_tot_C","dres_C"):
    print(" post hoc Spearman over 84 arms (%s, still) = %.2f"%(key,spearmanr(ra[key],ra.still)[0]))
u=df.dropna(subset=["unch"]); u=u[u.k<=128]
for key in ("ex_tot_C","vw_ex_C","dres_C"):
    print(" post hoc Spearman over 24 arms (%s, unch) = %.2f, (%s, cc)=%.2f"%(key,spearmanr(u[key],u.unch)[0],key,spearmanr(u[key],u.cc)[0]))
for k in (64,128):
    rr=ra[ra.arm.str.startswith(f"rand_{k}_")]
    print(f" within rand_{k}: Spearman(dres_C,still)=%.2f (dres_span_O,still)=%.2f (dres_host_O,still)=%.2f (dres_C,task)=%.2f"%(spearmanr(rr.dres_C,rr.still)[0],spearmanr(rr.dres_span_O,rr.still)[0],spearmanr(rr.dres_host_O,rr.still)[0],spearmanr(rr.dres_C,rr.task)[0]))
df.to_csv(B+"arms_fwd_dose.csv",index=False)
print("== 2. clean rows edited ==")
rmC=np.concatenate([rows[n]["rmax"] for n in range(nO+nR,nO+nR+nC)],axis=-1)   # L,H,rows
ed=(rmC>tau[:,:,None]).mean(-1)
print(" share of clean answer rows with any external entry above tau: median over heads %.2f; at top_128 heads median %.2f; at 429 capture heads %.2f"%(np.median(ed),np.median(ed[arms['top_128']]),np.median(ed[arms['capture429']])))
