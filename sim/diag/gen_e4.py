#!/usr/bin/env python3
"""E4 calibration for PREREG2: victims and probes against a synthetic bubble; probes against each kernel. Then wrap-safe gemm cells."""
import random
A,B="0-19","20-39"
V={"ffma":"--kind=ffma","triad":"--kind=triad","gemm":"--kind=gemm","g2k":"--kind=gemm,--gemm-n=2048",
   "t8":"--kind=triad,--triad-mb=8","t32":"--kind=triad,--triad-mb=32"}
R="--kind=stride,--stride=128,--triad-mb=128"
GAP={1:0,0.5:555,0.25:1665}
arms={}
for f in (1200,2900):
    for v,a in V.items():
        arms[f"{v}_s_{f}"]=(f,[f"{A},{a}"])
        for d,g in GAP.items():
            arms[f"{v}_b{d}_{f}"]=(f,[f"{A},{a}",f"{B},{R},--gap-us={g}"])
    for p in ("t8","t32"):
        for k in ("ffma","triad","gemm","g2k"):
            arms[f"{p}_on_{k}_{f}"]=(f,[f"{A},{V[p]}",f"{B},{V[k]}"])
random.seed(17); out=[]
for rep in (1,2,3):
    c=[f"{n}_r{rep} {f} 12 "+" ".join(s) for n,(f,s) in arms.items()]; random.shuffle(c); out+=c
open("e4.cells","w").write("\n".join(out)+"\n"); print(len(arms),len(out))
