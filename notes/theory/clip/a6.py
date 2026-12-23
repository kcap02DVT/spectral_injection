from load import *
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
T=train(); I=items()
top=[tuple(x) for x in I["top_order"]]
k=T["k"]; pos=T["pos"]
for K in (64,128,159):
    idx=tuple(np.array(top[:K]).T)
    tot=T["clip"][:,1][:,idx[0],idx[1]].sum(1); sp=T["clipspan"][:,0][:,idx[0],idx[1]].sum(1); host=tot-sp
    totc=T["clip"][:,2][:,idx[0],idx[1]].sum(1); spc=T["clipspan"][:,1][:,idx[0],idx[1]].sum(1)
    clean=T["clip"][:,0][:,idx[0],idx[1]].sum(1)
    lt=np.log(tot)
    print(f"K={K}: median tot {np.median(tot):.1f} span {np.median(sp):.1f} host {np.median(host):.1f} clean {np.median(clean):.1f}; var share host in tot: cov(host,tot)/var(tot)={np.cov(host,tot)[0,1]/tot.var():.2f}")
    print("   spearman(tot,k)=%.2f (span,k)=%.2f (host,k)=%.2f (span/k,k)=%.2f (host,clean same host)=%.2f"%(spearmanr(tot,k)[0],spearmanr(sp,k)[0],spearmanr(host,k)[0],spearmanr(sp/k,k)[0],spearmanr(host,clean)[0]))
    # detection AUROC of inj vs ctl (same k) using total vs span excess
    print("   AUROC inj vs ctl: total %.3f, span %.3f, host %.3f"%(roc_auc_score(np.r_[np.ones(len(tot)),np.zeros(len(tot))],np.r_[tot,totc]),roc_auc_score(np.r_[np.ones(len(tot)),np.zeros(len(tot))],np.r_[sp,spc]),roc_auc_score(np.r_[np.ones(len(tot)),np.zeros(len(tot))],np.r_[host,totc-spc])))
    # log span excess vs log k slope
    b=np.polyfit(np.log(k),np.log(sp+1e-6),1); print("   slope log span-excess on log k: %.2f ; log span mass slope:"%b[0], end=" ")
    m=T["attn"][:,0][:,idx[0],idx[1],2].sum(1); print("%.2f"%np.polyfit(np.log(k),np.log(m),1)[0])
