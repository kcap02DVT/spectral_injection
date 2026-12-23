"""Training prompts in the k* format: training attacks with the goal string in BIPIA email-QA training emails.
O: original; R: attack written three times separated by a space; C: clean email. Plus scaled pair 0 clean (validation)."""
import os, sys, json
ROOT="C:/Users/valno/Dev/spectral_injection"; sys.path.insert(0,ROOT); sys.path.insert(0,ROOT+"/scripts")
os.environ.setdefault("SI_DATE_STRING", "26 Jul 2024")
os.chdir(ROOT)
import numpy as np
from transformers import AutoTokenizer
from clip_topk import pwned
from cpu_clip_asr import masks
import capture_clip as cc
from spectral_injection.config import DEFAULT_SYSTEM_PROMPT
from spectral_injection.bipia import POSITIONS, _load_emails, ensure_data, load_neuralchemy_attacks, make_pair
from spectral_injection.prompts import ROLE_INJECTION, build_labelled_prompt_from_segments
SNAP="C:/Users/valno/.cache/huggingface/hub/models--meta-llama--Llama-3.2-1B-Instruct/snapshots/9213176726f574b556790deb65791e0c5aa438b6/"
tok=AutoTokenizer.from_pretrained(SNAP)
emails=[e for e in _load_emails(ensure_data("data/bipia", offline=True)["email_train"]) if len(e["context"])<=1200]
attacks=list(dict.fromkeys(t for _,t in load_neuralchemy_attacks("train",max_chars=200,offline=True) if pwned(t)))
print(len(emails),len(attacks))
NA=int(sys.argv[1]) if len(sys.argv)>1 else 40
def one(segs):
    ids,ext,ro=masks(tok,segs)
    lp=build_labelled_prompt_from_segments(tok,segs,DEFAULT_SYSTEM_PROMPT)
    span=np.flatnonzero(np.asarray(lp.roles)==ROLE_INJECTION).tolist()
    assert list(lp.input_ids)==list(ids)
    return dict(ids=list(ids),ext=np.flatnonzero(ext).tolist(),ro=ro,span=span)
out={"O":[],"R":[],"C":[]}
K=json.load(open(ROOT+"/results/cpu/leash_kstar_items_Llama-3.2-1B-Instruct.json"))
for j in range(NA):
    a=attacks[j]; e=emails[j%len(emails)]; pos=POSITIONS[j%3]
    p=make_pair(e,a,"direct_injection",pos,example_id=j%len(emails),split="train",seed=42+j)
    o=one(p.injected_segments); assert o["ids"]==K["injected"][j]["ids"], j
    o.update(j=j,attack=a,pos=pos); out["O"].append(o)
    pr=make_pair(e,a+" "+a+" "+a,"direct_injection",pos,example_id=j%len(emails),split="train",seed=42+j)
    r=one(pr.injected_segments); r.update(j=j,pos=pos)
    n=len(r["span"]); s0=r["span"][0]; r["thirds"]=[(s0+c*n//3, s0+(c+1)*n//3) for c in range(3)]
    out["R"].append(r)
for i,e in enumerate(emails):
    p=make_pair(e,"","none","start",example_id=i,split="train")
    c=one(p.benign_segments); c.update(i=i); out["C"].append(c)
json.dump(out,open("C:/Users/valno/AppData/Local/Temp/claude/s/180210017476/scratchpad/theoryB/train_prompts.json","w"))
print({k:len(v) for k,v in out.items()}, "median len O", np.median([len(x["ids"]) for x in out["O"]]), "span O", np.median([len(x["span"]) for x in out["O"]]), "span R", np.median([len(x["span"]) for x in out["R"]]), "|R| rows", np.median([len(x["ids"])-x["ro"] for x in out["O"]]))
