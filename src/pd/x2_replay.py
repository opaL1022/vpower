"""Replay X2 / X1 on the real 972415 windows (12-05, 0 SU).  usage: x2_replay.py <results/g3/ac_972415> <src/pd> <src/pyhook44>
For each load segment (rate) of the _kcD arm (g2 = (a), g6 = (c)): window pools per rung, in time order, from that segment
(fallback: the nearest segment with >= 10 windows of that rung). The controller is run for as many windows as the segment had;
at its current rung it reads the next window of that rung's pool (cyclic, time order kept so queue trends survive).
Inputs per window = what the hook logs: T_v, T_l (contended windows), rho_p = bp/dt, queue-head wait, mean decode gap / SLO.
Population = the pd_prio_go arm's requests at that rate (g1 for (a), g5 for (c)): an origin-population approximation (the
real hook would use the requests finished at the committed rung, ~4 s lagged). SLOs from the arm's slo.json.
Output per segment: dwell % by rung for X2, X1 and the actual ES9-D run, X2 guard / probe / reset counts. 3 cyclic offsets.
"""
import bisect
import collections
import glob
import json
import statistics as S
import sys

R, cdir, hdir = sys.argv[1:4]
sys.path.insert(0, cdir); sys.path.insert(0, hdir)
from bwa_ctrl7 import X1     # noqa: E402
from bwa_ctrl8 import X2     # noqa: E402
from bwa_ctrl9 import X3     # noqa: E402
from seg_stats import segments  # noqa: E402

import os
PROG = os.environ.get("X2_PROG") == "1"
SUF = os.environ.get("X2_SUF", "_kcD")
TNEAR = os.environ.get("X2_TNEAR") == "1"   # nearest-in-time window selection   # the BWA arm whose windows form the pools (972546: _kcX2)   # 12-05: feed wall-clock progress rates (X3 candidate)
LAD = ["pm@40", "pm40", "pm55", "pm70", "pm85", "pmoe", "Y4", "Y2", "Y1"]; O = 5
A = "pdpriogo_p256_v3_kE_kL_kI_kV4096_kO_kX4_kC"


def reqs(p):
    d = json.load(open(p))
    return [(t * 1e3, S.mean(it) * 1e3) for t, it, e in zip(d["ttfts"], d["itls"], d["errors"]) if not e and it]


for sc, g, gp, segs in (("a", 2, 1, ["r11", "r12", "r13", "r14", "r15", "r16"]), ("c", 6, 5, ["r3", "r3.5", "r4", "r4.5", "r5"])):
    slo = json.load(open(glob.glob(f"{R}/g{g}/*slo.json")[0]))
    Sv = slo.get("tpot_ms") or slo.get("TPOT") or list(slo.values())[0]; Sl = slo.get("ttft_ms") or slo.get("TTFT") or list(slo.values())[1]
    SG = segments(glob.glob(f"{R}/g{g}/*{SUF}.bwa.jsonl")[0], f"{R}/pk_g{g}.out")
    order = list(SG)
    print(f"({sc}) SLO TPOT {Sv:.1f} ms TTFT {Sl:.0f} ms")
    data = {}
    for sg in segs:
        pools = {}
        for r in LAD:
            cands = sorted(order, key=lambda o: abs(order.index(o) - order.index(sg)))
            for o in cands:
                ws = [w for w in SG[o] if w["rung"] == r]
                if len(ws) >= 10:
                    pools[r] = (o, ws); break
        data[sg] = (pools, reqs(f"{R}/g{gp}/{A}.{sg}.json"), len(SG[sg]), collections.Counter(w["rung"] for w in SG[sg]))

    def step(c, nm, pools, pop, ptr):
        r = LAD[c.cur]
        if r not in pools:
            r = LAD[c.cur + (1 if c.cur < O else -1)]
        o, ws = pools[r]
        if TNEAR and o == ptr.get("_seg"):   # 12-05: the window of rung r nearest in time to the replay clock (paired probes in
            ts = ptr["_ts"].setdefault(r, [x["t"] for x in ws])   # the real hook are adjacent in time; cyclic pools mixed times)
            j = bisect.bisect_left(ts, ptr["_t0"] + ptr["_k"] * 0.05); j = min(len(ws) - 1, max(0, j + ptr.get(r, 0) % 3 - 1))
            w = ws[j]; ptr[r] = ptr.get(r, 0) + 1; ptr["_k"] += 1
        else:
            w = ws[ptr.get(r, 0) % len(ws)]; ptr[r] = ptr.get(r, 0) + 1
        tv, tl = (w["tv"], w["tl"]) if w["cont"] and w.get("tv") and w.get("tl") else (None, None)
        if PROG and tv is not None:   # wall-clock progress (ref ms per wall ms) instead of busy-time T
            tv, tl = tv * (w["bd"] + w.get("yms", 0)) / (w["dt"] * 1e3), tl * w["bp"] / (w["dt"] * 1e3)
        if nm in ("X2", "X3"):
            c.observe(tv, tl, pop, Sv, Sl, rho=w["bp"] / (w["dt"] * 1e3), head=w["head"], gap=w["raw"][0])
        else:
            c.observe(tv, tl, pop, Sv, Sl)
        return LAD[c.i]   # committed rung (probe windows excluded from the dwell)

    for mode in ("continuous", "fresh"):
        print(f"  -- {mode}: " + ("one controller through all segments in order" if mode == "continuous" else "a new controller per segment"))
        dws = {(nm, sg): collections.Counter() for nm in ("X3", "X2") for sg in segs}
        for nm, C in (("X3", X3), ("X2", X2)):
            for off in range(3):
                c = C(len(LAD), O); ptr = {}
                for sg in segs:
                    pools, pop, nwin, act = data[sg]
                    if mode == "fresh":
                        c = C(len(LAD), O)
                    ptr = {r: off * 97 for r in pools}
                    ptr.update(_seg=sg, _ts={}, _t0=SG[sg][0]["t"], _k=off * 7)
                    for _ in range(nwin):
                        dws[(nm, sg)][step(c, nm, pools, pop, ptr)] += 1
        for sg in segs:
            pools, pop, nwin, act = data[sg]
            print(f"  {sg:5s} windows {nwin:5d} | ES9-D actual: " + " ".join(f"{k}:{100 * v / nwin:.0f}" for k, v in act.most_common(5)))
            for nm in ("X3", "X2"):
                dw = dws[(nm, sg)]; tot = sum(dw.values())
                lim = sum(dw[k] for k in LAD[:O]) / tot; yl = sum(dw[k] for k in LAD[O + 1:]) / tot
                print(f"        {nm}: " + " ".join(f"{k}:{100 * dw[k] / tot:.0f}" for k in LAD if dw[k] and 100 * dw[k] / tot >= 1)
                      + f"   [limit-prefill side {100 * lim:.0f}%, yield side {100 * yl:.0f}%, pm40 {100 * dw['pm40'] / tot:.0f}%]")
