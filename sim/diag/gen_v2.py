#!/usr/bin/env python3
"""Fresh validation cells for PREREG2. Written and frozen before any of this data exists."""
import os, random, sys
sys.path.insert(0, os.path.abspath(".."))
os.chdir("..")
from model2 import load
hw, ks, I = load(); os.chdir("diag")
A,B="0-19","20-39"
V={"ffma":"--kind=ffma","triad":"--kind=triad","gemm":"--kind=gemm","g2k":"--kind=gemm,--gemm-n=2048"}
pairs=[("ffma","triad"),("ffma","gemm"),("triad","gemm"),("gemm","gemm"),("triad","triad"),("ffma","ffma"),("gemm","g2k"),("triad","g2k"),("ffma","g2k")]
arms={}
for a,b in pairs:
    for f in (1200,1600,2300,2900):
        arms[f"{a}+{b}_{f}"]=(f,[f"{A},{V[a]}",f"{B},{V[b]}"])
for a,b in (("gemm","triad"),("triad","gemm"),("gemm","gemm")):
    for f in (1600,2900):
        g=round(ks[b].t(f)*1000)   # duty 0.5
        arms[f"{a}+{b}gap0.5_{f}"]=(f,[f"{A},{V[a]}",f"{B},{V[b]},--gap-us={g}"])
random.seed(23); out=[]
for r in (1,2,3):
    c=[f"{n}_r{r} {f} 12 "+" ".join(s) for n,(f,s) in arms.items()]; random.shuffle(c); out+=c
open("v2.cells","w").write("\n".join(out)+"\n"); print(len(arms),len(out))
