from load import *
T=train(); C=cells()
print({k:(v.shape if hasattr(v,'shape') else len(v)) for k,v in T.items()})
print("measures in cells:", len(C))
tau=np.load(S+"tau.npz")["tau"]; I=items(); tau_g=np.array(I["tau"])
from scipy.stats import spearmanr, pearsonr
print("tau scaled vs gen: spearman", spearmanr(tau.ravel(),tau_g.ravel())[0], "median ratio", np.median(tau_g/tau))
clip=T["clip"]  # P,3,L,H  clean,inj,ctl
print("median over pairs of total excess at all heads: clean %.1f inj %.1f ctl %.1f"%tuple(np.median(clip.sum((2,3)),0)))
top=[tuple(x) for x in I["top_order"]]
print("n top_order",len(top), top[:5])
m=clip.mean(0)  # 3,L,H
span=T["clipspan"].mean(0) # 2,L,H
for k in (16,32,64,128,159,429):
    hs=top[:k]; idx=tuple(np.array(hs).T)
    print(k, "clean %.2f inj %.2f ctl %.2f span_inj %.2f span_ctl %.2f"%(m[0][idx].sum(),m[1][idx].sum(),m[2][idx].sum(),span[0][idx].sum(),span[1][idx].sum()))
