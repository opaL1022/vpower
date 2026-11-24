#!/usr/bin/env python3
"""mkplan.py -- write campaign plan files (see campaign.sh).  Edit the tables below, re-run, scp to mini.
usage: mkplan.py screen <wl-key> <rate1,rate2,...> <n> <reps> > plan_x.txt
       mkplan.py grid   <wl-key> <arm>  <rate1,...> <n> <reps> > plan_y.txt
       mkplan.py solo   <arm> <L1,L2,...> <L_out> <n>  > plan_z.txt
"""
import sys

WL = {"a": "fixed:2048:256", "b": "fixed:512:512", "c": "sharegpt"}
CTX_PER_SLOT = 3072  # covers 2048+256, 512+512 and ShareGPT (<=2048 in + <=1024 out)

# arm -> (np, b, ub, fa, cont-batching)
ARMS = {
    "np16_b2048_ub512": (16, 2048, 512, "on", True),
    "np16_b1024_ub512": (16, 1024, 512, "on", True),
    "np16_b512_ub512": (16, 512, 512, "on", True),
    "np16_b256_ub256": (16, 256, 256, "on", True),
    "np16_b128_ub128": (16, 128, 128, "on", True),
    "np16_b2048_ub2048": (16, 2048, 2048, "on", True),
    "np16_b1024_ub1024": (16, 1024, 1024, "on", True),
    "np8_b512_ub512": (8, 512, 512, "on", True),
    "np32_b512_ub512": (32, 512, 512, "on", True),
    "np16_b512_ub512_faoff": (16, 512, 512, "off", True),
    "np16_b512_ub512_nocb": (16, 512, 512, "on", False),
    "np8_b2048_ub512": (8, 2048, 512, "on", True),
    "np4_b2048_ub512": (4, 2048, 512, "on", True),
    "np4_b512_ub512": (4, 512, 512, "on", True),
    "np8_b256_ub256": (8, 256, 256, "on", True),
}


def sargs(arm):
    np_, b, ub, fa, cb = ARMS[arm]
    return f"-c {np_ * CTX_PER_SLOT} -np {np_} -b {b} -ub {ub} -fa {fa} " + ("-cb" if cb else "-nocb")


def line(name, arm, bargs, model="q3b"):
    return f"{name} | {model} | {sargs(arm)} | {bargs}"


mode = sys.argv[1]
if mode == "screen":
    wk, rates, n, reps = sys.argv[2], [float(x) for x in sys.argv[3].split(",")], int(sys.argv[4]), int(sys.argv[5])
    arms = sys.argv[6].split(",") if len(sys.argv) > 6 else list(ARMS)
    for rep in range(1, reps + 1):      # all arms rep1, then all arms rep2 (reps separated in time)
        for arm in arms:
            for r in rates:
                print(line(f"scr_{wk}_{arm}_r{r}_rep{rep}", arm, f"--wl {WL[wk]} --mode open --rate {r} --n {n} --seed 1"))
elif mode == "grid":
    wk, arm, rates, n, reps = sys.argv[2], sys.argv[3], [float(x) for x in sys.argv[4].split(",")], int(sys.argv[5]), int(sys.argv[6])
    for rep in range(1, reps + 1):
        for r in rates:
            print(line(f"grid_{wk}_{arm}_r{r}_rep{rep}", arm, f"--wl {WL[wk]} --mode open --rate {r} --n {n} --seed 1"))
elif mode == "ref":
    # upper references on one arm: decode-alone bursts (C requests at t=0) and prefill-alone (n_predict=1)
    arm, L, lo_burst, Cs, prefill_conc = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), [int(x) for x in sys.argv[5].split(",")], [int(x) for x in sys.argv[6].split(",")]
    for C in Cs:
        print(line(f"refD_{arm}_L{L}_C{C}_rep1", arm, f"--wl fixed:{L}:{lo_burst} --mode burst --conc {C} --n {C} --seed 4"))
    for c in prefill_conc:
        print(line(f"refP_{arm}_L{L}_c{c}_rep1", arm, f"--wl fixed:{L}:1 --mode closed --conc {c} --n {8 * c} --seed 5"))
elif mode == "solo":
    arm, Ls, lo, n = sys.argv[2], [int(x) for x in sys.argv[3].split(",")], int(sys.argv[4]), int(sys.argv[5])
    for L in Ls:
        print(line(f"solo_{arm}_L{L}_o{lo}_rep1", arm, f"--wl fixed:{L}:{lo} --mode closed --conc 1 --n {n} --seed 3"))
