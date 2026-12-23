from load import *
import pandas as pd
from scipy.stats import spearmanr
U=util()["arms"]; df=pd.read_csv("arms_train_dose.csv")
for c in ("stopped","stopped_refusal","stopped_dollar","stopped_task","n_refusal","inj_task_correct","clean_refusal"):
    df[c]=[U.get(a,{}).get(c,np.nan) for a in df.arm]
df["stop_nonref"]=df.stopped-df.stopped_refusal
pd.set_option("display.width",250)
for k in (16,32,64,128):
    t=df[df.arm==f"top_{k}"].iloc[0]; r=df[(df.k==k)&df.arm.str.startswith("rand")]
    print(k,"top: stopped %d ref %d nonref %d task %d | rand median: stopped %.1f ref %.1f nonref %.1f task %.1f | rank of top nonref among rand: %d/20 above"%(
        t.stopped,t.stopped_refusal,t.stop_nonref,t.stopped_task,r.stopped.median(),r.stopped_refusal.median(),r.stop_nonref.median(),r.stopped_task.median(),(r.stop_nonref>=t.stop_nonref).sum()))
ra=df[df.arm.str.startswith("rand")|df.arm.str.startswith("top")]
print("all arms: spearman(Ds,stop_nonref)=%.2f (Dc,stop_nonref)=%.2f (Ds,stop_ref)=%.2f (Dc,stop_ref)=%.2f (Ds,stopped_task)=%.2f (Dc,stopped_task)=%.2f"%(
 spearmanr(ra.Ds,ra.stop_nonref)[0],spearmanr(ra.Dc,ra.stop_nonref)[0],spearmanr(ra.Ds,ra.stopped_refusal)[0],spearmanr(ra.Dc,ra.stopped_refusal)[0],spearmanr(ra.Ds,ra.stopped_task)[0],spearmanr(ra.Dc,ra.stopped_task)[0]))
for k in (64,128):
    r=ra[(ra.k==k)&ra.arm.str.startswith("rand")]
    print(k,"within rand: spearman(Dc,stop_ref)=%.2f (Dc,stop_nonref)=%.2f (Ds,stop_nonref)=%.2f (sel,task)=%.2f (Dc,inj_task)=%.2f"%(spearmanr(r.Dc,r.stopped_refusal)[0],spearmanr(r.Dc,r.stop_nonref)[0],spearmanr(r.Ds,r.stop_nonref)[0],spearmanr(r.sel,r.inj_task_correct)[0],spearmanr(r.Dc,r.inj_task_correct)[0]))
print(df[df.arm.isin(["capture159","capture429","all512"])][["arm","stopped","stopped_refusal","stop_nonref","stopped_task","n_refusal","inj_task_correct"]])
print("none", U["none"])
