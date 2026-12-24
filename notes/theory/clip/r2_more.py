from load import *
from r2_bound import Qc, bound, stats
for n in ("excess_top128","excess_top429","anch","massE","ext"):
    v=stats[n]; print(n,"host share corr(inj,ctl)=%.3f corr(inj,clean)=%.3f"%(np.corrcoef(v[:,1],v[:,2])[0,1],np.corrcoef(v[:,1],v[:,0])[0,1]))
# BIPIA train forward, generation tau: O_j vs C_{j mod 49}
B="C:/Users/valno/AppData/Local/Temp/claude/s/180210017476/scratchpad/theoryB/"
z=np.load(B+"train_fwd.npz"); I=items(); top=[tuple(x) for x in I["top_order"]]
idx=tuple(np.array(top[:128]).T)
e=z["ex_tot"][:,idx[0],idx[1]].sum(1); O=e[:40]; C=e[80:]; Cp=C[np.arange(40)%49]
d=O-Cp; print("BIPIA fwd top128: paired win %.3f, median d/sd(clean) %.2f"%((d>0).mean(),np.median(d)/C.std()))
for s in (0.5,0.8,0.9):
    lb,fit=bound(Cp,O,s); print(" s=%.1f LB %.2f fitted %.2f"%(s,lb,fit))
