from load import *
B="C:/Users/valno/AppData/Local/Temp/claude/s/180210017476/scratchpad/theoryB/"
z=dict(np.load(B+"train_fwd3.npz")); SP=json.load(open(B+"split_prompts.json"))
I=items(); top=[tuple(x) for x in I["top_order"]]; pos=np.array([x["pos"] for x in SP])
for k in (128,429):
    idx=tuple(np.array(top[:k]).T)
    g=lambda key: z[key][:,idx[0],idx[1]].sum(1)
    O=slice(0,40); C=slice(40,80)
    print(f"k={k}")
    for c in ("S","Hl","Hg"):
        print(f"  {c}: excess O {np.median(g('ex_'+c)[O]):.2f} C {np.median(g('ex_'+c)[C]):.2f} | dres O {np.median(g('dres_'+c)[O]):.1f} C {np.median(g('dres_'+c)[C]):.1f} | mass O {np.median(g('mass_'+c)[O]):.2f} C {np.median(g('mass_'+c)[C]):.2f}")
    tot=lambda key,s: sum(g(f"{key}_{c}")[s] for c in ("S","Hl","Hg"))
    dO=tot("ex",O); dC=tot("ex",C)
    exS=g("ex_S")[O]; exHg=g("ex_Hg")[O]-g("ex_Hg")[C]; exHl=g("ex_Hl")[O]-g("ex_Hl")[C]
    print(f"  paired excess difference O-C: median {np.median(dO-dC):.2f} = span {np.median(exS):.2f} + H> {np.median(exHg):.2f} + H< {np.median(exHl):.2f}; share of mean difference: span {exS.mean()/(dO-dC).mean():.2f}, H> {exHg.mean()/(dO-dC).mean():.2f}, H< {exHl.mean()/(dO-dC).mean():.2f}")
    r=g("dres_Hg"); rS=g("dres_S")
    for p_ in ("start","middle","end"):
        m=pos==p_
        print(f"   {p_}: n={m.sum()} H> excess O-C {np.median((g('ex_Hg')[O]-g('ex_Hg')[C])[m]):.2f}, H< excess O-C {np.median((g('ex_Hl')[O]-g('ex_Hl')[C])[m]):.2f}, span excess {np.median(exS[m]):.2f}")
