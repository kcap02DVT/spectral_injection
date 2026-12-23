from load import *
import pickle
B="C:/Users/valno/AppData/Local/Temp/claude/s/180210017476/scratchpad/theoryB/"
z=dict(np.load(B+"train_fwd2.npz")); ar=pickle.load(open(B+"train_fwd2_arms.pkl","rb"))
P=json.load(open(B+"train_prompts.json")); nO,nR,nC=40,40,49
O=np.arange(nO); C=np.arange(80,129)
I=items(); top=[tuple(x) for x in I["top_order"]]
def mk(hs):
    m=np.zeros((16,32),bool)
    for l,h in hs: m[l,h]=True
    return m
for k in (128,429):
    m=mk(top[:k])
    for nm,idx in (("O",O),("C",C)):
        g=lambda key: z[key][idx][:,m].sum()
        print(f"k={k} {nm}: deviation from null edit: sink {g('dev_sink')/g('nullnorm'):.3f} x |null|, KL-proportional {g('dev_prop')/g('nullnorm'):.3f} x |null|; e*|o_rest| / e*|v0| = {g('orest_norm')/g('dev_sink'):.2f}; residual move KL/sink {g('dres_prop')/g('dres_sink'):.2f}")
# per-head: share of heads where KL deviates more
m=mk(top[:128]); ds=z["dev_sink"][O][:,m].sum(0); dp=z["dev_prop"][O][:,m].sum(0); print("share of top-128 heads where KL rule deviates more than sink:", (dp>ds).mean())
for a in ("top_64","top_128","rand_128_0","rand_128_1","capture159","capture429"):
    if a not in ar: continue
    for nm,idx in (("O",O),("C",C)):
        vec=ar[a]["vec"][idx].sum(1); tri=ar[a]["tri"][idx].sum(1); xn=ar[a]["xnorm"][idx]
        nl=(ar[a]["vec"][idx]>0).sum(1)
        rel=(ar[a]["vec"][idx]/np.maximum(xn,1e-9)).sum(1)   # sum over layers of (sum_i |dx_i|)/(sum_i |x_i|)
        print(f"{a} {nm}: vec/tri {np.median(vec/tri):.2f}; summed over layers relative residual move {np.median(rel):.3f} (max layer {np.median((ar[a]['vec'][idx]/np.maximum(xn,1e-9)).max(1)):.4f})")
