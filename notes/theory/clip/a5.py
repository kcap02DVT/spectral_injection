from load import *
import csv
from scipy.stats import spearmanr
T=train()
rows=list(csv.DictReader(open(S+"train/cells.csv",encoding="utf-8")))
dz=np.zeros((16,32)); mean=np.zeros((16,32)); sd=np.zeros((16,32)); dzr=np.zeros((16,32))
for r in rows:
    if r["level"]=="head" and r["measure"]=="salience_readout" and r["contrast"]=="injected-control":
        l,h=int(r["layer"]),int(r["head"]); dz[l,h]=float(r["dz_adj"]); mean[l,h]=float(r["mean_adj"]); sd[l,h]=float(r["sd"]); dzr[l,h]=float(r["dz"])
clip=T["clip"]; c=clip[:,0].mean(0); i=clip[:,1].mean(0); x=clip[:,2].mean(0); s=T["clipspan"][:,0].mean(0); sx=T["clipspan"][:,1].mean(0)
anch=T["anch"]; sink=np.median(anch[:,0,:,:,2],0); ent=np.median(anch[:,0,:,:,3],0); mext=np.median(anch[:,0,:,:,1],0); mx=np.median(anch[:,0,:,:,5],0)
tau=np.load(S+"tau.npz")["tau"]
sel=(s-sx)/(c+1e-9)
f=lambda a,b: spearmanr(a.ravel(),b.ravel())[0]
print("per-head Spearman over 512 heads:")
print(" dz vs clean excess %.2f | mean effect vs clean excess %.2f | sd(pair diff) vs clean excess %.2f"%(f(dz,c),f(mean,c),f(sd,c)))
print(" dz vs span-specific excess (s-sx) %.2f | dz vs selectivity (s-sx)/c %.2f | mean vs selectivity %.2f"%(f(dz,s-sx),f(dz,sel),f(mean,sel)))
print(" clean excess vs sink share %.2f, vs entropy %.2f, vs ext mass %.2f, vs max mean-row weight/tau %.2f, vs tau %.2f"%(f(c,sink),f(c,ent),f(c,mext),f(c,mx/tau),f(c,tau)))
print(" dz vs sink %.2f, dz vs entropy %.2f, dz vs ext mass %.2f, mean effect vs ext mass %.2f, dz vs layer %.2f"%(f(dz,sink),f(dz,ent),f(dz,mext),f(mean,mext),f(dz,np.arange(16)[:,None]*np.ones((1,32)))))
# within-layer partial: rank within layer
def wl(a): return np.argsort(np.argsort(a,1),1)
print(" within-layer ranks: dz vs clean %.2f, dz vs sel %.2f, dz vs sink %.2f, dz vs ext mass %.2f"%(f(wl(dz),wl(c)),f(wl(dz),wl(sel)),f(wl(dz),wl(sink)),f(wl(dz),wl(mext))))
# share of injected excess that is span-specific over all heads
print("total over 512 heads: clean %.0f inj %.0f ctl %.0f span_inj %.0f span_ctl %.0f"%(c.sum(),i.sum(),x.sum(),s.sum(),sx.sum()))
# fraction of clean prompts with nonzero excess per head
nz=(clip[:,0]>0).mean(0); print("share of clean prompts with nonzero excess: median over heads %.3f, q10 %.3f"%(np.median(nz),np.quantile(nz,0.1)))
np.savez("head_stats.npz",dz=dz,mean=mean,sd=sd,c=c,i=i,x=x,s=s,sx=sx,sink=sink,ent=ent,mext=mext,mx=mx,tau=tau)
