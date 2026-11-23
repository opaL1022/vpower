#!/usr/bin/env python3
"""E3: shared resource. gemm order (footprint vs caches), neighbour footprint, access stride. All at 2900 MHz."""
import random
A,B="0-19","20-39"; T="--kind=triad"; G="--kind=gemm"
arms={}
for n in (1024,2048,8192):
    g=f"{G},--gemm-n={n}"
    arms[f"n{n}_s"]=[f"{A},{g}"]; arms[f"n{n}_s40"]=[f"all,{g}"]; arms[f"n{n}_gg"]=[f"{A},{g}",f"{B},{g}"]; arms[f"n{n}_tg"]=[f"{A},{T}",f"{B},{g}"]
arms["n4096_s"]=[f"{A},{G}"]; arms["n4096_gg"]=[f"{A},{G}",f"{B},{G}"]; arms["n4096_tg"]=[f"{A},{T}",f"{B},{G}"]  # same-batch controls
for m in (2,8,32):
    t=f"{T},--triad-mb={m}"
    arms[f"t{m}_s"]=[f"{A},{t}"]; arms[f"t{m}_g"]=[f"{A},{t}",f"{B},{G}"]; arms[f"t{m}_t"]=[f"{A},{t}",f"{B},{t}"]
for st in (128,8192):
    r=f"--kind=stride,--stride={st},--triad-mb=128"
    arms[f"r{st}_s"]=[f"{A},{r}"]; arms[f"r{st}_s40"]=[f"all,{r}"]; arms[f"r{st}_rr"]=[f"{A},{r}",f"{B},{r}"]; arms[f"r{st}_g"]=[f"{A},{r}",f"{B},{G}"]
random.seed(13); out=[]
for rep in (1,2,3):
    c=[f"{n}_r{rep} 2900 12 "+" ".join(s) for n,s in arms.items()]; random.shuffle(c); out+=c
open("e3.cells","w").write("\n".join(out)+"\n"); print(len(arms),len(out))
