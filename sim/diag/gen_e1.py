#!/usr/bin/env python3
"""E1: scheduling vs hardware. Is gemm+gemm's slowdown process time-slicing? Fixed seed; repeat is the outer loop."""
import random
A,B="0-19","20-39"; g="--kind=gemm"; f="--kind=ffma"; t="--kind=triad"; L="--kind=ffma,--ffma-iters=100000"
two=lambda k,m0=A,m1=B,k1=None: f"all,--threads=2,{k},--mask0={m0},--mask1={m1}"+(f",--kind1={k1}" if k1 else "")
arms={"s_gA":[f"{A},{g}"],"s_gB":[f"{B},{g}"],"s_g40":[f"all,{g}"],
"gg_disj":[f"{A},{g}",f"{B},{g}"],"gg_same":[f"{A},{g}",f"{A},{g}"],"gg_1proc":[two(g)],"gg_1proc_same":[two(g,A,A)],
"s_fA":[f"{A},{f}"],"ff_disj":[f"{A},{f}",f"{B},{f}"],"ff_same":[f"{A},{f}",f"{A},{f}"],"ff_1proc":[two(f)],
"s_LA":[f"{A},{L}"],"LL_disj":[f"{A},{L}",f"{B},{L}"],"LL_same":[f"{A},{L}",f"{A},{L}"],
"Lg_disj":[f"{A},{L}",f"{B},{g}"],"fg_disj":[f"{A},{f}",f"{B},{g}"],
"s_tA":[f"{A},{t}"],"tg_disj":[f"{A},{t}",f"{B},{g}"],"tg_same":[f"{A},{t}",f"{A},{g}"],"tg_1proc":[two(t,k1="gemm")],"tt_disj":[f"{A},{t}",f"{B},{t}"]}
random.seed(11); out=[]
for r in (1,2,3):
    c=[f"{n}_r{r} 2900 12 "+" ".join(s) for n,s in arms.items()]; random.shuffle(c); out+=c
open("e1.cells","w").write("\n".join(out)+"\n"); print(len(out))
