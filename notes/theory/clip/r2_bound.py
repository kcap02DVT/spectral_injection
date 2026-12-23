from load import *
from sklearn.metrics import roc_auc_score
A="C:/Users/valno/AppData/Local/Temp/claude/s/180210017476/scratchpad/theoryA/oof/"
T=train(); I=items(); top=[tuple(x) for x in I["top_order"]]
P=1018
stats={}
for k in (16,128,429):
    idx=tuple(np.array(top[:k]).T); c=T["clip"][:,:,idx[0],idx[1]].sum(-1)   # P,3
    stats[f"excess_top{k}"]=c
    stats[f"logexcess_top{k}"]=np.log(c)
sp=T["clipspan"]; 
for n in ("anch","massE","ext","content","resid","hostE"):
    stats[n]=np.load(A+n+".npy").reshape(P,3)
def Qc(x,D):
    x=np.sort(x); j=np.searchsorted(x,x+D,side="left"); return ((j-np.arange(len(x)))/len(x)).max()
def bound(cl,inj,s):
    d=inj-cl; best=-1; bestD=None
    for D in np.quantile(d,np.linspace(0.5,1.0,51)):
        b=s-Qc(cl,D)-(d>D).mean()
        if b>best: best,bestD=b,D
    t=np.quantile(inj,1-s); fit=(cl>=t).mean()
    return max(best,0),fit
print("stat | paired win inj>clean, inj>ctl | median d/sd(clean) | AUROC inj vs clean | s=0.5: LB / fitted gate | s=0.8 | s=0.9")
for n,v in stats.items():
    cl,inj,ctl=v[:,0],v[:,1],v[:,2]
    d=inj-cl; r=[f"{(d>0).mean():.3f}",f"{(inj>ctl).mean():.3f}",f"{np.median(d)/cl.std():.2f}",f"{roc_auc_score(np.r_[np.ones(P),np.zeros(P)],np.r_[inj,cl]):.3f}"]
    for s in (0.5,0.8,0.9):
        lb,fit=bound(cl,inj,s); r.append(f"{lb:.2f}/{fit:.2f}")
    print(n," | ".join(r))
