import json, sys, numpy as np
sys.path.insert(0,"C:/Users/valno/AppData/Local/Temp/claude/s/180210017476/scratchpad/theoryB")
import fwd
B="C:/Users/valno/AppData/Local/Temp/claude/s/180210017476/scratchpad/theoryB/"
P=json.load(open(B+"train_prompts.json"))
tau=json.load(open("C:/Users/valno/Dev/spectral_injection/results/cpu/clip_detect_Llama-3.2-1B-Instruct.json"))["tau"]
allp=P["O"]+P["R"]+P["C"]
fwd.run(allp,tau,B+"train_fwd.npz")
