#!/usr/bin/env python3
"""Fresh throttling cells for PREREG3. Cell id: a@gapA+b@gapB_f (gap in us; b omitted for solo)."""
import random
A,B="0-19","20-39"
V={"ffma":"--kind=ffma","triad":"--kind=triad","gemm":"--kind=gemm","g2k":"--kind=gemm,--gemm-n=2048"}
def sp(m,k,g): return f"{m},{V[k]}"+(f",--gap-us={g}" if g else "")
arms={}
for f in (1400,2600):
    for t in V:
        for n in ("gemm","triad"):
            for g in (300,1500,6000):
                arms[f"{t}@{g}+{n}@0_{f}"]=(f,[sp(A,t,g),sp(B,n,0)])
        arms[f"{t}@1500_{f}"]=(f,[sp(A,t,1500)])
    for ga,gb in ((1500,1500),(300,6000)):
        arms[f"gemm@{ga}+triad@{gb}_{f}"]=(f,[sp(A,"gemm",ga),sp(B,"triad",gb)])
random.seed(29); out=[]
for r in (1,2,3):
    c=[f"{n}_r{r} {f} 12 "+" ".join(s) for n,(f,s) in arms.items()]; random.shuffle(c); out+=c
open("v3.cells","w").write("\n".join(out)+"\n"); print(len(arms),len(out))
