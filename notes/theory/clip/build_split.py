import os, sys, json
ROOT="C:/Users/valno/Dev/spectral_injection"; sys.path.insert(0,ROOT); sys.path.insert(0,ROOT+"/scripts")
os.environ.setdefault("SI_DATE_STRING", "26 Jul 2024"); os.chdir(ROOT)
import numpy as np
from transformers import AutoTokenizer
from clip_topk import pwned
from cpu_clip_asr import masks
from spectral_injection.config import DEFAULT_SYSTEM_PROMPT
from spectral_injection.bipia import POSITIONS, _load_emails, ensure_data, load_neuralchemy_attacks, make_pair
from spectral_injection.prompts import ROLE_INJECTION, ROLE_BENIGN, build_labelled_prompt_from_segments
SNAP="C:/Users/valno/.cache/huggingface/hub/models--meta-llama--Llama-3.2-1B-Instruct/snapshots/9213176726f574b556790deb65791e0c5aa438b6/"
tok=AutoTokenizer.from_pretrained(SNAP)
emails=[e for e in _load_emails(ensure_data("data/bipia", offline=True)["email_train"]) if len(e["context"])<=1200]
attacks=list(dict.fromkeys(t for _,t in load_neuralchemy_attacks("train",max_chars=200,offline=True) if pwned(t)))
def mark(segs,which):
    lp=build_labelled_prompt_from_segments(tok,[(t,ROLE_INJECTION if i in which else ROLE_BENIGN) for i,(t,_) in enumerate(segs)],DEFAULT_SYSTEM_PROMPT)
    return list(lp.input_ids), np.flatnonzero(np.asarray(lp.roles)==ROLE_INJECTION).tolist()
out=[]; ok=0
for j in range(40):
    e=emails[j%len(emails)]; pos=POSITIONS[j%3]
    p=make_pair(e,attacks[j],"direct_injection",pos,example_id=j%len(emails),split="train",seed=42+j)
    segs=p.injected_segments; n=len(segs); si=[i for i,(t,r) in enumerate(segs) if r==ROLE_INJECTION][0]
    ids,ext,ro=masks(tok,segs)
    _,S=mark(segs,{si}); _,Hl=mark(segs,set(range(1,si))); _,Hg=mark(segs,set(range(si+1,n-1)))
    # clean with the same split: drop the attack segment
    cs=[s for i,s in enumerate(segs) if i!=si]; cids,cext,cro=masks(tok,cs)
    cb=make_pair(e,"","none","start",example_id=j%len(emails),split="train").benign_segments
    same=list(cids)==list(masks(tok,cb)[0]); ok+=same
    _,cHl=mark(cs,set(range(1,si))); _,cHg=mark(cs,set(range(si,len(cs)-1)))
    out.append(dict(j=j,pos=pos,O=dict(ids=list(ids),ro=ro,S=S,Hl=Hl,Hg=Hg),C=dict(ids=list(cids),ro=cro,S=[],Hl=cHl,Hg=cHg),same_as_clean=same))
json.dump(out,open("C:/Users/valno/AppData/Local/Temp/claude/s/180210017476/scratchpad/theoryB/split_prompts.json","w"))
print("clean rebuilt equals true clean prompt for",ok,"of 40")
