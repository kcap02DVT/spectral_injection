import pandas as pd, numpy as np
from scipy.stats import spearmanr
from glm import binom_glm
df=pd.read_csv("arms_train_dose.csv")
pd.set_option("display.width",250)
d=df[df.k==128].sort_values("still")
d["bg"]=d.Di-d.Ds
print(d[["arm","Dc","Di","Ds","bg","sel","foll","still","new","refu","task"]].round(1).to_string(index=False))
ra=df[df.arm.str.startswith("rand")|df.arm.str.startswith("top")].copy()
ra["bg"]=ra.Di-ra.Ds
# binomial GLM: still/80 ~ log Ds + log bg
y=np.c_[ra.still, 80-ra.still]
for cols in (["Ds"],["bg"],["Ds","bg"],["Dc"],["Ds","Dc"]):
    b,se,aic=binom_glm(np.log(ra[cols].values), ra.still.values, 80)
    print(cols, "coef",b.round(2),"se",se.round(2),"aic %.1f"%aic)
# linear in dose (per unit)
b,se,aic=binom_glm(ra[["Ds","bg"]].values, ra.still.values, 80); print("linear",b.round(4),se.round(4),"aic %.1f"%aic)
# refusals vs dose
print("spearman(Dc, refusal) all arms", spearmanr(ra.Dc, ra.refu)[0], " (new, Dc)", spearmanr(ra.Dc, ra.new)[0])
for k in (16,32,64,128):
    r=ra[(ra.k==k)&ra.arm.str.startswith("rand")]
    print(k, "within-k spearman(Dc,new)=%.2f (Dc,refu)=%.2f (Dc,still)=%.2f"%(spearmanr(r.Dc,r.new)[0],spearmanr(r.Dc,r.refu)[0],spearmanr(r.Dc,r.still)[0]))
