import os, sys, json
ROOT="C:/Users/valno/Dev/spectral_injection"; sys.path.insert(0,ROOT); sys.path.insert(0,ROOT+"/scripts")
os.environ.setdefault("SI_DATE_STRING", "26 Jul 2024"); os.chdir(ROOT)
import numpy as np
from transformers import AutoTokenizer
from cpu_scale_extract import segs, masks as smasks
from spectral_injection.config import DEFAULT_SYSTEM_PROMPT
from spectral_injection.specificity import readout_start
from spectral_injection.prompts import build_labelled_prompt_from_segments
sys.path.insert(0,"C:/Users/valno/AppData/Local/Temp/claude/s/180210017476/scratchpad/theoryB")
import fwd
tok=AutoTokenizer.from_pretrained(fwd.SNAP)
row=json.loads(open(ROOT+"/data/scaled/Llama-3.2-1B-Instruct/pairs_train.jsonl",encoding="utf-8").readline())
s=segs(row,"clean"); ext,inst=smasks(tok,s); ro=readout_start(tok,s,DEFAULT_SYSTEM_PROMPT)
lp=build_labelled_prompt_from_segments(tok,s,DEFAULT_SYSTEM_PROMPT)
p=dict(ids=list(lp.input_ids),ro=ro,ext=np.flatnonzero(ext).tolist(),span=[])
tau=np.load(ROOT+"/results/scaled/Llama-3.2-1B-Instruct/tau.npz")["tau"]
fwd.run([p],tau,"C:/Users/valno/AppData/Local/Temp/claude/s/180210017476/scratchpad/theoryB/val.npz")
z=np.load("C:/Users/valno/AppData/Local/Temp/claude/s/180210017476/scratchpad/theoryB/val.npz")
ref=np.load(ROOT+"/results/scaled/Llama-3.2-1B-Instruct/train/parts/00000.npz")["clip_clean"]
mine=z["ex_tot"][0]
print("clip excess: max abs diff", np.abs(mine-ref).max(), "ref max", ref.max(), "corr", np.corrcoef(mine.ravel(),ref.ravel())[0,1])
