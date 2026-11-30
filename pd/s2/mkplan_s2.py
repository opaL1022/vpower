#!/usr/bin/env python3
"""mkplan_s2.py -- plan files for stage 2 (art, V100): pdserver vs the strongest llama-server baseline, for campaign_art.sh.
Same as mkplan_pd.py except: file prefix s2, the PD constants come from PD_PARAMS_s2.md (filled in when frozen), extra
modes 'probe' (saturation ladder) and 'cor' is written by hand.
usage: mkplan_s2.py solo  <arm> <wl-key> <L1,L2,..> <L_out> <n>
       mkplan_s2.py grid  <wl-key> <rates> <n> <rep> <arm1,arm2,...>   (arms interleaved per rep: all rates of arm1, then arm2 ...)
       mkplan_s2.py screen <wl-key> <rates> <n> <reps> <arm1,...>
       mkplan_s2.py probe <wl-key> <rates> <n> <arm>
"""
import sys

WL = {"a": "fixed:2048:256", "b": "fixed:512:512", "d": "mix:512:4096:0.2:256"}
SLOT = {"a": 3072, "b": 3072, "d": 4608}          # per-slot context (PD_PARAMS.md section 2, unchanged)
# ---- frozen in PD_PARAMS_s2.md (do not edit after the freeze commit) ----
PU, GATE, TAIL, BUDGET = 256, 0, 16, None
SHORT_MAX, LONG_MIN, CHUNK, PEND_MAX = 1024, 2048, 2048, 16384
WINDOW, AGING = 20.0, 2.0
# -------------------------------------------------------------------------
PD = {
    "pd": "",
    "pd_nocompact": " --no-compact",
    "pd_noadapt": " --no-adaptive",
}


def pd_common():
    assert None not in (PU, GATE, BUDGET, WINDOW, AGING), "PD constants not frozen yet"
    return (f"--nd 32 --tail {TAIL} --short-max {SHORT_MAX} --long-min {LONG_MIN} --chunk {CHUNK} --pend-max {PEND_MAX} "
            f"--window {WINDOW:g} --aging {AGING:g} --pu {PU} --gate {GATE} --budget {BUDGET}")


def baseline(arm, wk):
    # np16_b2048_ub2048[_kvu|_faoff|_nocb]
    parts = arm.split("_")
    np_, b, ub = int(parts[0][2:]), int(parts[1][1:]), int(parts[2][2:])
    kvu = " -kvu" if "kvu" in parts[3:] else ""
    fa = "off" if "faoff" in parts[3:] else "on"
    cb = "-nocb" if "nocb" in parts[3:] else "-cb"
    return f"-c {np_ * SLOT[wk]}{kvu} -np {np_} -b {b} -ub {ub} -fa {fa} {cb}"


def sargs(arm, wk):
    if arm.startswith("pd"):
        return f"@pd --slot-ctx {SLOT[wk]} {pd_common()}" + PD[arm]
    return baseline(arm, wk)


def line(name, arm, wk, bargs):
    return f"{name} | q3b | {sargs(arm, wk)} | {bargs}"


argv = sys.argv[1:]
mode = argv[0]
if mode == "solo":
    arm, wk, Ls, lo, n = argv[1], argv[2], [int(x) for x in argv[3].split(",")], int(argv[4]), int(argv[5])
    for L in Ls:
        print(line(f"s2solo_{wk}_{arm}_L{L}_o{lo}_rep1", arm, wk, f"--wl fixed:{L}:{lo} --mode closed --conc 1 --n {n} --seed 3"))
elif mode == "grid":
    wk, rates, n, rep, arms = argv[1], [float(x) for x in argv[2].split(",")], int(argv[3]), int(argv[4]), argv[5].split(",")
    for arm in arms:
        for r in rates:
            print(line(f"s2grid_{wk}_{arm}_r{r}_rep{rep}", arm, wk, f"--wl {WL[wk]} --mode open --rate {r} --n {n} --seed 1"))
elif mode == "screen":
    wk, rates, n, reps, arms = argv[1], [float(x) for x in argv[2].split(",")], int(argv[3]), int(argv[4]), argv[5].split(",")
    for rep in range(1, reps + 1):
        for arm in arms:
            for r in rates:
                print(line(f"s2scr_{wk}_{arm}_r{r}_rep{rep}", arm, wk, f"--wl {WL[wk]} --mode open --rate {r} --n {n} --seed 1"))
elif mode == "probe":
    wk, rates, n, arm = argv[1], [float(x) for x in argv[2].split(",")], int(argv[3]), argv[4]
    for r in rates:
        print(line(f"s2sat_{wk}_{arm}_r{r}_rep1", arm, wk, f"--wl {WL[wk]} --mode open --rate {r} --n {n} --seed 1"))
