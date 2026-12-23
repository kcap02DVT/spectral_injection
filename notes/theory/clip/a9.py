import pandas as pd, numpy as np
from scipy.stats import spearmanr
from glm import binom_glm
d0=pd.read_csv("arms_train_dose.csv"); d1=pd.read_csv("arms_run1_train_dose.csv")
u=d0.dropna(subset=["unch"])  # includes capture159, capture429, all512
print(u[["arm","Dc","unch","cc"]].sort_values("Dc").to_string(index=False))
b,se,_=binom_glm(np.log(u.Dc.values)[:,None], np.round(u.unch.values*50), 50); print("unch coef incl. big arms",b.round(2))
bc,_,_=binom_glm(np.log(u.Dc.values)[:,None], u.cc.values, 24); print("cc coef",bc.round(2))
sig=lambda z:1/(1+np.exp(-z))
d1=d1[d1.arm.str.startswith("top")|d1.arm.str.startswith("rand")].copy()
d1["p_unch"]=sig(b[0]+b[1]*np.log(d1.Dc)); d1["p_cc"]=24*sig(bc[0]+bc[1]*np.log(d1.Dc))
for k in (159,192,256):
    t=d1[d1.arm==f"top_{k}"].iloc[0]; r=d1[d1.arm.str.startswith(f"rand_{k}_")]
    print(k,"top unch %.2f cc %.1f | rand median unch %.2f [%.2f-%.2f] cc %.1f"%(t.p_unch,t.p_cc,r.p_unch.median(),r.p_unch.min(),r.p_unch.max(),r.p_cc.median()))
rng=np.random.default_rng(0); sims=[spearmanr(d1.Dc, rng.binomial(50,d1.p_unch)/50)[0] for _ in range(2000)]
print("TH3c proxy: median %.2f [%.2f, %.2f] P(<=-0.6)=%.2f"%(np.median(sims),*np.quantile(sims,[.05,.95]),np.mean(np.array(sims)<=-0.6)))
