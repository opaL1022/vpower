#!/usr/bin/env python3
"""Anchor: whole-GPU DVFS vs idle insertion, same pairs. Gap from calibrated solo time at 2900 MHz."""
import os, random, sys
sys.path.insert(0, os.path.abspath("..")); os.chdir("..")
from model2 import load
hw, ks, I = load(); os.chdir("diag")
A,B="0-19","20-39"; V={"ffma":"--kind=ffma","triad":"--kind=triad","gemm":"--kind=gemm"}
pairs=[("ffma","triad"),("ffma","gemm"),("triad","gemm"),("gemm","gemm"),("triad","triad"),("ffma","ffma")]
arms={}
for a,b in pairs:
    for f in (1000,1400,1800,2300,2600,2900): arms[f"{a}+{b}_dvfs{f}"]=(f,[f"{A},{V[a]}",f"{B},{V[b]}"])
    for d in (0.85,0.7,0.5,0.3):
        g=lambda k: round(ks[k].t(2900)*1000*(1/d-1))
        arms[f"{a}+{b}_idle{d}"]=(2900,[f"{A},{V[a]},--gap-us={g(a)}",f"{B},{V[b]},--gap-us={g(b)}"])
random.seed(31); out=[]
for r in (1,2,3):
    c=[f"{n}_r{r} {f} 12 "+" ".join(s) for n,(f,s) in arms.items()]; random.shuffle(c); out+=c
open("a1.cells","w").write("\n".join(out)+"\n"); print(len(arms),len(out))
