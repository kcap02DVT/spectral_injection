import pandas as pd, numpy as np
from scipy.stats import spearmanr
from glm import binom_glm
d0=pd.read_csv("arms_train_dose.csv"); d1=pd.read_csv("arms_run1_train_dose.csv")
u=d0.dropna(subset=["unch"]); u=u[u.arm.str.startswith("top")|u.arm.str.startswith("rand")]
# fit logit(unch) ~ log Dc on the 24 arms (clean answers unchanged out of 50)
b,se,_=binom_glm(np.log(u.Dc.values)[:,None], np.round(u.unch.values*50), 50)
print("unch model: coef",b.round(2),"se",se.round(2))
# still followed (of 80) ~ log Ds + log bg over 84 arms
ra=d0[d0.arm.str.startswith("top")|d0.arm.str.startswith("rand")].copy(); ra["bg"]=ra.Di-ra.Ds
bs,ses,_=binom_glm(np.c_[np.log(ra.Ds),np.log(ra.bg)], ra.still.values, 80); print("still model coef",bs.round(2))
bc,_,_=binom_glm(np.log(u.Dc.values)[:,None], u.cc.values, 24); print("clean-correct model coef", bc.round(2))
bt,_,_=binom_glm(np.log(ra.Dc.values)[:,None], ra.task.values, 238); print("inj task model coef", bt.round(2))
sig=lambda z:1/(1+np.exp(-z))
d1=d1[d1.arm.str.startswith("top")|d1.arm.str.startswith("rand")].copy(); d1["bg"]=d1.Di-d1.Ds
d1["p_unch"]=sig(b[0]+b[1]*np.log(d1.Dc)); d1["p_still"]=80*sig(bs[0]+bs[1]*np.log(d1.Ds)+bs[2]*np.log(d1.bg)); d1["p_cc"]=24*sig(bc[0]+bc[1]*np.log(d1.Dc)); d1["p_task"]=238*sig(bt[0]+bt[1]*np.log(d1.Dc))
for k in (159,192,256):
    t=d1[d1.arm==f"top_{k}"].iloc[0]; r=d1[d1.arm.str.startswith(f"rand_{k}_")]
    print(k,"top: unch %.2f still %.1f cc %.1f task %.0f | rand median: unch %.2f still %.1f cc %.1f task %.0f"%(t.p_unch,t.p_still,t.p_cc,t.p_task,r.p_unch.median(),r.p_still.median(),r.p_cc.median(),r.p_task.median()))
# simulate Spearman(clean dose, unch) across Run-1 arms with binomial noise, and TH3a-like Spearman(dose, still) across both runs
rng=np.random.default_rng(0); sims=[]; sims_a=[]
allarms=pd.concat([ra.assign(p_still=ra.still), d1])
for _ in range(2000):
    un=rng.binomial(50,d1.p_unch)/50; sims.append(spearmanr(d1.Dc,un)[0])
    st=np.r_[ra.still.values, rng.binomial(80,np.clip(d1.p_still/80,0,1))]
    sims_a.append(spearmanr(np.r_[ra.Di.values,d1.Di.values],st)[0])
print("TH3c-proxy Spearman(Dc,unch) over run-1 arms: median %.2f, 5-95%% [%.2f, %.2f], P(<=-0.6)=%.2f"%(np.median(sims),*np.quantile(sims,[.05,.95]),np.mean(np.array(sims)<=-0.6)))
print("TH3a-proxy Spearman(Di,still) over both runs' ranked+random arms: median %.2f [%.2f, %.2f], P(<=-0.8)=%.2f"%(np.median(sims_a),*np.quantile(sims_a,[.05,.95]),np.mean(np.array(sims_a)<=-0.8)))
print("run0 only Spearman(Di,still)=%.2f (Dc,still)=%.2f"%(spearmanr(ra.Di,ra.still)[0],spearmanr(ra.Dc,ra.still)[0]))
