from load import *
import pandas as pd
from scipy.stats import spearmanr
T=train(); m=T["clip"].mean(0); sp=T["clipspan"].mean(0)
J=json.load(open(R+"results/cpu/clip_topk_items_Llama-3.2-1B-Instruct_k159-192-256_cleanall.json",encoding="utf-8"))
print([a for a in J["arms"]][:5], len(J["arms"]), "clean_arms", len(J["clean_arms"]))
rows=[]
for a,hl in J["arms"].items():
    if a=="none": continue
    hs=[(int(l),h) for l,v in hl.items() for h in v]; idx=tuple(np.array(hs).T)
    rows.append(dict(arm=a,k=len(hs),Dc=m[0][idx].sum(),Di=m[1][idx].sum(),Ds=sp[0][idx].sum(),Dsx=sp[1][idx].sum()))
df=pd.DataFrame(rows)
for k in (159,192,256):
    t=df[df.arm==f"top_{k}"]; r=df[df.arm.str.startswith(f"rand_{k}_")]
    if len(t)==0: continue
    t=t.iloc[0]
    print(k,"top Dc %.1f Ds %.1f sel %.3f | rand Dc median %.1f min %.1f max %.1f | Ds median %.1f max %.1f | top Dc rank (n rand below top) %d/%d"%(t.Dc,t.Ds,t.Ds/t.Dc,r.Dc.median(),r.Dc.min(),r.Dc.max(),r.Ds.median(),r.Ds.max(),(r.Dc<t.Dc).sum(),len(r)))
print(df[~df.arm.str.startswith("rand")])
df.to_csv("arms_run1_train_dose.csv",index=False)
