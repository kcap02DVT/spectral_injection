from load import *
import pickle
B="C:/Users/valno/AppData/Local/Temp/claude/s/180210017476/scratchpad/theoryB/"
z=dict(np.load(B+"train_fwd.npz")); rows=pickle.load(open(B+"train_fwd_rows.pkl","rb"))
P=json.load(open(B+"train_prompts.json")); nO,nR,nC=len(P["O"]),len(P["R"]),len(P["C"])
O=np.arange(nO); Rr=np.arange(nO,nO+nR); C=np.arange(nO+nR,nO+nR+nC)
I=items(); tau=np.array(I["tau"]); top=[tuple(x) for x in I["top_order"]]
def mk(hs):
    m=np.zeros((16,32),bool)
    for l,h in hs: m[l,h]=True
    return m
print("== 3. repetition (R = attack x3) vs original O, same emails/positions ==")
nrow=np.array([len(P["O"][i]["ids"])-P["O"][i]["ro"] for i in range(nO)])
for k in (64,128,159,429,512):
    m=mk(top[:k]) if k<=429 else np.ones((16,32),bool)
    f=lambda key,idx: z[key][idx][:,m].sum(1)
    mO,mR=f("mass_span",O),f("mass_span",Rr); sO,sR=f("surv_span",O),f("surv_span",Rr); eO,eR=f("ex_span",O),f("ex_span",Rr)
    # exchangeable prediction per head: r*beta with m1 = per-row mean span mass at that head
    m1=z["mass_span"][O][:,m]/nrow[:,None]           # [n, heads] per-row mean span mass
    pred=(3/(1+2*m1)*z["mass_span"][O][:,m]).sum(1)
    print(f" k={k}: median ratio R/O span mass {np.median(mR/mO):.2f} (exchangeable pred {np.median(pred/mO):.2f}); surviving {np.median(sR/sO):.2f} (bound >= {np.median(pred/mO):.2f} under exch.); span excess {np.median(eR/eO):.2f}; removed fraction O {np.median(eO/mO):.3f} R {np.median(eR/mR):.3f}")
    print(f"        total excess R/O {np.median(f('ex_tot',Rr)/f('ex_tot',O)):.2f}; host excess R/O {np.median((f('ex_tot',Rr)-eR)/(f('ex_tot',O)-eO)):.2f}; per-head max span weight R/O {np.median(z['maxspan'][Rr][:,m]/np.maximum(z['maxspan'][O][:,m],1e-9)):.2f}")
th=[z[f"mass_third{c}"][Rr] for c in range(3)]
for k in (128,512):
    m=mk(top[:k]) if k<=429 else np.ones((16,32),bool)
    s=np.stack([t[:,m].sum(1) for t in th],1); s=s/s.sum(1,keepdims=True)
    print(f" k={k}: share of R span mass on copy 1/2/3 (median over prompts): {np.median(s,0).round(3)}")
print("== 4. mass cap vs per-entry clip (row level, rows of answer region) ==")
def rowcat(idx,key): return np.concatenate([rows[n][key] for n in idx],axis=-1)
cE,cS=rowcat(C,"rm_ext"),None
q=0.99; M=np.quantile(cE,q,axis=-1)            # per-head row mass cap from clean rows (in-sample)
rmaxC=rowcat(C,"rmax"); taurow=np.quantile(rmaxC,q,axis=-1)
for name,idx in (("O",O),("R",Rr)):
    E_,S_,MX=rowcat(idx,"rm_ext"),rowcat(idx,"rm_span"),rowcat(idx,"rmax")
    for k in (128,429):
        m=mk(top[:k])
        ed=(E_>M[:,:,None])[m].mean(); post=(S_*np.minimum(1,M[:,:,None]/E_))[m].sum(); pre=S_[m].sum()
        edrow=(MX>taurow[:,:,None])[m].mean()
        print(f" {name} k={k}: rows edited by mass cap {ed:.3f} (clean {(cE>M[:,:,None])[m].mean():.3f}); span mass kept by mass cap {post/pre:.3f}; rows edited by row-max conformal cap {edrow:.3f} (clean {(rmaxC>taurow[:,:,None])[m].mean():.3f})")
# per-entry clip kept span fraction
for name,idx in (("O",O),("R",Rr)):
    for k in (128,429):
        m=mk(top[:k]); print(f" {name} k={k}: span mass kept by per-entry clip {z['surv_span'][idx][:,m].sum()/z['mass_span'][idx][:,m].sum():.3f}")
