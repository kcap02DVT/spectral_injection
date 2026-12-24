from load import *
import pandas as pd
from scipy.stats import spearmanr
B="C:/Users/valno/AppData/Local/Temp/claude/s/180210017476/scratchpad/theoryB/"
df=pd.read_csv(B+"arms_fwd_dose.csv")
for a in ("top_64","top_128","top_159","top_256","capture429"):
    r=df[df.arm==a].iloc[0]; print(a,"ex_tot O %.1f C %.1f ratio %.2f | span share of O excess %.2f | dres O %.1f C %.1f | dres_span_O %.1f dres_host_O %.1f"%(r.ex_tot_O,r.ex_tot_C,r.ex_tot_O/r.ex_tot_C,r.ex_span_O/r.ex_tot_O,r.dres_O,r.dres_C,r.dres_span_O,r.dres_host_O))
z=dict(np.load(B+"train_fwd.npz"))
print("v0 norm / median ext value norm, median over heads:", np.median(z["v0norm"][:40]/z["vnorm_ext"][:40]))
# capture origin check on scaled train: share capture vs r_ctl(1-r_ctl) and CV of logit vs share capture
hs=np.load(B+"head_stats.npz"); T=train(); A=T["attn"][...,2]  # P,2,L,H readout salience
ri,rc=A[:,0],A[:,1]
share=(ri-rc).mean(0); lg=(np.log(ri/(1-ri))-np.log(rc/(1-rc))).mean(0); var=(rc*(1-rc)).mean(0)
cap=np.zeros((16,32),bool)
J=json.load(open(R+"results/cpu/scaled/capture_heads_Llama-3.2-1B-Instruct_test_id.json"))
for l,h in J["capture_heads_train"]: cap[l,h]=True
print("Spearman over heads (share capture, mean r_ctl(1-r_ctl)) = %.2f; (share capture, logit capture)=%.2f"%(spearmanr(share.ravel(),var.ravel())[0],spearmanr(share.ravel(),lg.ravel())[0]))
cv=lambda x: x.std()/abs(x.mean())
print("CV across capture heads: share %.2f logit %.2f; share of heads with positive mean logit capture %.3f, positive share capture %.3f"%(cv(share[cap]),cv(lg[cap]),(lg>0).mean(),(share>0).mean()))
print("median logit capture over capture heads %.3f, over all %.3f"%(np.median(lg[cap]),np.median(lg)))
print("Spearman(logit capture, sink share) %.2f, (logit capture, entropy) %.2f, (share capture, sink) %.2f"%(spearmanr(lg.ravel(),hs['sink'].ravel())[0],spearmanr(lg.ravel(),hs['ent'].ravel())[0],spearmanr(share.ravel(),hs['sink'].ravel())[0]))
