#!/usr/bin/env python3
"""Generate shuffled measurement cell lists. Fixed seed; repeat is the outer loop so drift does not alias into f."""
import random
KINDS=["ffma","triad","gemm"]; F=[600,1000,1400,1800,2300,2900]; S=12
# approx kernel time (ms) at 20 CU, only used to pick a gap; the effective duty is measured
def t0(k,f): return {"ffma":0.31*2900/f,"triad":2.0,"gemm":1.5*2900/f+3.9}[k]
def gap(k,f,d): return round(t0(k,f)*1000*(1/d-1))
def calib():
    out=[]
    for r in range(1,4):
        c=[]
        for k in KINDS:
            for f in F:
                c.append(f"{k}_20_{f}_r{r} {f} 0 {S} {k},0-19,0")
                c.append(f"{k}_10_{f}_r{r} {f} 0 {S} {k},0-9,0")
            for f in (1400,2900):
                c.append(f"{k}_40_{f}_r{r} {f} 0 {S} {k},0-39,0")
                for d in (0.75,0.3):
                    c.append(f"{k}_20gap{d}_{f}_r{r} {f} 0 {S} {k},0-19,{gap(k,f,d)}")
        for f in F: c.append(f"idle_{f}_r{r} {f} 0 10 none")
        random.shuffle(c); out+=c
    return out
def valid():
    pairs=[("ffma","triad"),("ffma","gemm"),("triad","gemm"),("ffma","ffma"),("triad","triad"),("gemm","gemm")]
    quads=[("ffma","triad","gemm","ffma"),("triad","triad","ffma","ffma")]
    M2=["0-19","20-39"]; M4=["0-9","10-19","20-29","30-39"]
    out=[]
    for r in range(1,4):
        c=[]
        for a,b in pairs:
            for f in (1200,2000,2900):
                c.append(f"{a}+{b}_{f}_r{r} {f} 0 {S} {a},{M2[0]},0 {b},{M2[1]},0")
        if r<3:
            for q in quads:
                for f in (1200,2900):
                    c.append(f"{'+'.join(q)}_{f}_r{r} {f} 0 {S} "+" ".join(f"{k},{m},0" for k,m in zip(q,M4)))
            for k in KINDS:
                c.append(f"{k}_gap0.5_2000_r{r} 2000 0 {S} {k},0-19,{gap(k,2000,0.5)}")
            for k in ("ffma","gemm"):
                c.append(f"cpu32_{k}_auto_r{r} auto 32 {S} {k},0-19,0")
        for k,o in (("ffma","gemm"),("triad","gemm")):
            for f in (1200,2900):
                c.append(f"{k}gap0.5+{o}_{f}_r{r} {f} 0 {S} {k},{M2[0]},{gap(k,f,0.5)} {o},{M2[1]},0")
        random.shuffle(c); out+=c
    return out
random.seed(20261101)
open("mini/calib.cells","w").write("\n".join(calib())+"\n")
open("mini/valid.cells","w").write("\n".join(valid())+"\n")
