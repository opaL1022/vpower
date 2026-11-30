#!/usr/bin/env python3
"""mkplan_pd.py -- plan files for stage 1 (pdserver vs the strongest llama-server baseline), for campaign_pd.sh.
usage: mkplan_pd.py solo  <arm> <wl-key> <L1,L2,..> <L_out> <n>
       mkplan_pd.py grid  <wl-key> <rates> <n> <rep> <arm1,arm2,...>   (arms interleaved per rep: all rates of arm1, then arm2 ...)
       mkplan_pd.py screen <wl-key> <rates> <n> <reps> <arm1,...>
Arms: baseline arms 'np16_b2048_ub2048' etc. (llama-server, -c np*SLOT), PD arms 'pd_*' (pdserver, see PD below).
"""
import sys

WL = {"a": "fixed:2048:256", "b": "fixed:512:512", "d": "mix:512:4096:0.2:256"}
SLOT = {"a": 3072, "b": 3072, "d": 4608}          # per-slot context (PD_PARAMS.md section 2)
PD_COMMON = "--nd 32 --tail 16 --short-max 1024 --long-min 2048 --chunk 2048 --pend-max 16384 --window 80 --aging 8"
PD = {  # pd arm -> extra pdserver args (pu/gate filled from PD_PARAMS.md section 1)
    "pd": "--pu {PU} --gate {GATE}",
    "pd_nocompact": "--pu {PU} --gate {GATE} --no-compact",
    "pd_noadapt": "--pu {PU} --gate {GATE} --no-adaptive",
}
PU, GATE = None, None  # set from PD_PARAMS (command line --pu/--gate)


def baseline(arm, wk):
    # np16_b2048_ub2048[_kvu]
    parts = arm.split("_")
    np_, b, ub = int(parts[0][2:]), int(parts[1][1:]), int(parts[2][2:])
    kvu = " -kvu" if "kvu" in parts[3:] else ""
    return f"-c {np_ * SLOT[wk]}{kvu} -np {np_} -b {b} -ub {ub} -fa on -cb"


def sargs(arm, wk):
    if arm.startswith("pd"):
        return f"@pd --slot-ctx {SLOT[wk]} {PD_COMMON} " + PD[arm].format(PU=PU, GATE=GATE)
    return baseline(arm, wk)


def line(name, arm, wk, bargs):
    return f"{name} | q3b | {sargs(arm, wk)} | {bargs}"


argv = sys.argv[1:]
if "--pu" in argv:
    k = argv.index("--pu"); PU = int(argv[k + 1]); del argv[k:k + 2]
if "--gate" in argv:
    k = argv.index("--gate"); GATE = int(argv[k + 1]); del argv[k:k + 2]
mode = argv[0]
if mode == "solo":
    arm, wk, Ls, lo, n = argv[1], argv[2], [int(x) for x in argv[3].split(",")], int(argv[4]), int(argv[5])
    for L in Ls:
        print(line(f"s1solo_{wk}_{arm}_L{L}_o{lo}_rep1", arm, wk, f"--wl fixed:{L}:{lo} --mode closed --conc 1 --n {n} --seed 3"))
elif mode == "grid":
    wk, rates, n, rep, arms = argv[1], [float(x) for x in argv[2].split(",")], int(argv[3]), int(argv[4]), argv[5].split(",")
    for arm in arms:
        for r in rates:
            print(line(f"s1grid_{wk}_{arm}_r{r}_rep{rep}", arm, wk, f"--wl {WL[wk]} --mode open --rate {r} --n {n} --seed 1"))
elif mode == "screen":
    wk, rates, n, reps, arms = argv[1], [float(x) for x in argv[2].split(",")], int(argv[3]), int(argv[4]), argv[5].split(",")
    for rep in range(1, reps + 1):
        for arm in arms:
            for r in rates:
                print(line(f"s1scr_{wk}_{arm}_r{r}_rep{rep}", arm, wk, f"--wl {WL[wk]} --mode open --rate {r} --n {n} --seed 1"))
