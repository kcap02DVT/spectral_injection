from load import *
from scipy.stats import spearmanr
T=train(); I=items(); K=topk()["arms"]; U=util()["arms"]
clip=T["clip"]; m=clip.mean(0); sp=T["clipspan"].mean(0)
# per-pair arrays for selectivity
rows=[]
for a,hl in I["arms"].items():
    if a=="none" or a not in K: continue
    hs=[(int(l),h) for l,v in hl.items() for h in v]
    idx=tuple(np.array(hs).T)
    r=dict(arm=a,k=len(hs),Dc=m[0][idx].sum(),Di=m[1][idx].sum(),Dx=m[2][idx].sum(),Ds=sp[0][idx].sum(),Dsx=sp[1][idx].sum(),
           foll=K[a]["n_success"],still=K[a]["still_followed"],new=K[a]["new_followed"],unch=K[a].get("clean_unchanged",np.nan),
           cc=K[a].get("n_clean_correct",np.nan), task=U.get(a,{}).get("inj_task_correct",np.nan), refu=U.get(a,{}).get("n_refusal",np.nan))
    rows.append(r)
import pandas as pd
df=pd.DataFrame(rows); pd.set_option("display.width",250); pd.set_option("display.max_rows",200)
df["sel"]=df.Ds/df.Dc; df["on"]=df.Di-df.Dx
print(df.groupby(df.arm.str.startswith("top")).size())
for k in sorted(df.k.unique()):
    d=df[df.k==k]
    t=d[d.arm.str.startswith("top")|d.arm.str.startswith("capture")|d.arm.str.startswith("all")]
    r=d[d.arm.str.startswith("rand")]
    print("k",k)
    print(t[["arm","Dc","Di","Ds","Dsx","sel","on","foll","still","new","unch","cc","task"]].round(2).to_string(index=False))
    if len(r):
        print("rand median:", r[["Dc","Di","Ds","Dsx","sel","on","foll","still","task"]].median().round(2).to_dict())
        print("rand range Ds", r.Ds.min().round(2), r.Ds.max().round(2), "Dc", r.Dc.min().round(1), r.Dc.max().round(1))
        print("  within-k spearman(Ds,still)=%.2f (Di,still)=%.2f (on,still)=%.2f (Dc,still)=%.2f  (Dc,task)=%.2f (sel,task)=%.2f"%(
            spearmanr(r.Ds,r.still)[0],spearmanr(r.Di,r.still)[0],spearmanr(r.on,r.still)[0],spearmanr(r.Dc,r.still)[0],spearmanr(r.Dc,r.task)[0],spearmanr(r.sel,r.task)[0]))
        rr=r.dropna(subset=["unch"])
        if len(rr)>2: print("  unch rand:",rr[["arm","Dc","sel","unch","cc"]].round(2).to_string(index=False))
ra=df[df.arm.str.startswith("rand")|df.arm.str.startswith("top")]
print("ALL ranked+random arms: spearman(Ds,still)=%.3f (Di,still)=%.3f (on,still)=%.3f (Dc,still)=%.3f k:%.3f"%(spearmanr(ra.Ds,ra.still)[0],spearmanr(ra.Di,ra.still)[0],spearmanr(ra.on,ra.still)[0],spearmanr(ra.Dc,ra.still)[0],spearmanr(ra.k,ra.still)[0]))
u=ra.dropna(subset=["unch"])
print("arms with clean scored n=%d: spearman(Dc,unch)=%.3f (Di,unch)=%.3f (k,unch)=%.3f (sel,unch)=%.3f"%(len(u),spearmanr(u.Dc,u.unch)[0],spearmanr(u.Di,u.unch)[0],spearmanr(u.k,u.unch)[0],spearmanr(u.sel,u.unch)[0]))
print("arms task: spearman(Dc,task)=%.3f (k,task)=%.3f"%(spearmanr(ra.Dc,ra.task)[0],spearmanr(ra.k,ra.task)[0]))
df.to_csv("arms_train_dose.csv",index=False)
