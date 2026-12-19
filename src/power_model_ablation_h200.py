#!/usr/bin/env python3
"""Ablation of the power-cap time model on recorded H200 numbers (Qwen prefill kernels, jobs 484948, 484956, 485022). No GPU needed."""
import math
# (T us, MHz) at z=0, z=1 ; job 484948
K={'qkv':(1514,1401,1282,1679),'o':(1318,1373,1108,1649),'gate_up':(4227,1346,3451,1679),'down':(2432,1417,1958,1794),'FA3':(2034,1850,1881,1980),'SiLU':(412,1593,397,1980),'prnorm':(581,1812,579,1980)}
W0={'qkv':669,'o':691,'gate_up':692,'down':693,'FA3':688,'SiLU':698,'prnorm':699}; W1={'qkv':613,'o':625,'gate_up':678,'down':692,'FA3':585,'SiLU':618,'prnorm':618}
def fit(T0,f0,T1,f1):
    a=(T0-T1)/(1/f0-1/f1); return a,T0-a/f0
print("A. a/f+b fit and clock share a/f/T at z=0")
for k,(T0,f0,T1,f1) in K.items():
    a,b=fit(T0,f0,T1,f1); print(f"{k:8s} clock part {a/f0/T0:5.2f}  b {b:7.0f} us")
print("B. predict T(z=1) from z=0; errors %: fixed time | all clock-bound T~1/f | joules/700 | one common share(0.93) | per class (GEMM share from qkv only; others own)")
g=fit(*K['qkv']); sh=g[0]/K['qkv'][1]/K['qkv'][0]
for k,(T0,f0,T1,f1) in K.items():
    e=lambda p:100*(p/T1-1)
    J1=T1*W1[k]/700
    print(f"{k:8s} fixed {e(T0):+6.1f} | 1/f {e(T0*f0/f1):+6.1f} | J/700 {e(J1):+6.1f} | share0.93 {e(T0*(.93*f0/f1+.07)):+6.1f} | qkv share {sh:.2f}: {e(T0*(sh*f0/f1+1-sh)):+6.1f}")
print("B2. solo peak-clock assumption: T at 1980 vs real capped")
for k,(T0,f0,T1,f1) in K.items():
    a,b=fit(T0,f0,T1,f1); print(f"{k:8s} T(1980)/T(real) {(a/1980+b)/T0:5.2f}")
print("C. chain, per-layer ms, 47 layers")
base=dict(qkv=1.434,o=1.231,gu=3.848,down=2.331,silu=.438,fa3=2.473); F0=583.8
arms={'NO_SILU':({'silu':0},563.5,-2.8,1477),'SPIN_SILU':({'silu':.361},574.5,None,1479),'NO_FA3':({'fa3':0},481.7,None,1403),'SPIN_FA3':({'fa3':1.934},542.8,None,1546)}
meas={'NO_SILU':dict(qkv=1.436,o=1.231,gu=3.869,down=2.329,silu=0,fa3=2.474),'SPIN_SILU':dict(qkv=1.434,o=1.230,gu=3.843,down=2.340,silu=.361,fa3=2.472),'NO_FA3':dict(qkv=1.491,o=1.277,gu=3.994,down=2.414,silu=.453,fa3=0),'SPIN_FA3':dict(qkv=1.368,o=1.186,gu=3.676,down=2.218,silu=.418,fa3=1.934)}
for n,(ch,F,_,_) in arms.items():
    add=F0+47*sum(v-base[k] for k,v in ch.items()); lag=F0+47*sum(meas[n][k]-base[k] for k in base)
    print(f"{n:10s} real {F:6.1f} d {F-F0:+7.1f} | additive {add:6.1f} d {add-F0:+7.1f} ({100*(add/F-1):+.1f}%) | with measured neighbour change {lag:6.1f} d {lag-F0:+7.1f} ({100*(lag/F-1):+.1f}%)")
print("D. standalone sum vs chain (isolated equilibrium clocks):", {k:round(base[b]*1000/K[k][0],3) for k,b in (('qkv','qkv'),('o','o'),('gate_up','gu'),('down','down'),('FA3','fa3'),('SiLU','silu'))})
iso=(1514+1318+4227+2432+412+2034)/1000; print(' iso sum per layer',iso,'chain',sum(base.values()),'ratio',sum(base.values())/iso)
print("E. fixed per-batch overhead: T(n)=14.3+95.1n vs proportional from n=4")
for n,t in ((4,394.7),(5,489.6),(6,583.5),(7,678.6),(8,775.1)): print(n,f"linear {100*((14.3+95.1*n)/t-1):+.2f}%  proportional {100*(394.7/4*n/t-1):+.2f}%")
print("F. independent GEMM shape: ", 100*((.93*1485/1530+.07)-1), 100*(90.3/92.9-1), ' old shape M=32768 clock +20%, throughput +1%: predicts', 100*(1/(.93/1.2+.07)-1))
