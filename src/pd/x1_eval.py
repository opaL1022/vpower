"""Offline (0 SU) comparison of X1 (bwa_ctrl7, single variable x + counterfactual counting) with ES9-D (bwa_ctrl6, as in the
v2 smoke / formal run).  usage: x1_eval.py <results/a0 dir> <src/pd dir>   (12-05)
Data (same as src/pyhook44/rev_eval.py): 852615 / 852616 same node, pd_prio_go k=inf, Y4, Y2, Y1 at (a) 13 req/s and (c) 4 req/s,
1,000 requests each; SLO = 7.5 x the same job's mixed solo. Victim-side rungs V1 / V2 = 972208's (a) paired T deltas (pm85, part);
(c) has no V measurement -> V rungs' requests are the k=inf requests re-timed by the counterfactual (推論, not measured).
1. model check: does counterfactual counting from the k=inf requests + the arm's measured T predict the arm's attainment?
2. controller sim on the x ladder [V2, V1, pmoe, Y4, Y2, Y1]: per-window T = arm T + Gaussian noise (972208 clean-window sd),
   requests = the current rung's arm requests; projected attainment = dwell-weighted arm attainment. 4,000 windows x 5 seeds.
   ES9-D uses rev_eval's exact settings. Lower bound = k=inf arm; upper bound = best arm.
3. switch (a) -> (c) at window 3000 (load change): windows until X1 leaves the Y rungs; phase-2 dwell and projected attainment.
4. sensitivity of X1 to k (1.5 / 2 / 3) and eps (0.0005 / 0.005).
"""
import collections
import json
import math
import random
import statistics as S
import sys

R, cdir = sys.argv[1], sys.argv[2]
sys.path.insert(0, cdir)
from bwa_ctrl import VERSIONS   # noqa: E402
from bwa_ctrl6 import ES9       # noqa: E402
from bwa_ctrl7 import X1, dpass  # noqa: E402

SDV, SDL = 0.085, 0.054
SEEDS = range(100, 105)   # fresh seeds (0-4 were used while iterating the rule)


def load(p):
    d = json.load(open(p)); out = []
    for t, it, e in zip(d["ttfts"], d["itls"], d["errors"]):
        if not e and it:
            out.append((t * 1e3, S.mean(it) * 1e3))
    n = len(out)
    return out[n // 10: n - n // 10]


def solo(p):
    d = json.load(open(p))
    return S.median(d["ttfts"]) * 1e3, S.median([S.mean(i) for i in d["itls"] if i]) * 1e3


CASES = {"a": ("a0pra1_852615", "a0ps2a1_852616", "r13"), "c": ("a0prc1_852615", "a0ps2c1_852616", "r4")}
VD = {"V1": (0.060, -0.074), "V2": (0.088, -0.109)}
LADX = ["V2", "V1", "pmoe", "Y4", "Y2", "Y1"]; OX = 2
SC = {}
for sc, (j1, j2, r) in CASES.items():
    ts, vs = solo(f"{R}/{j1}_g0/mixed4096_p256_v3.solo.json"); SLL, SLV = 7.5 * ts, 7.5 * vs
    arms = {"pmoe": f"{j1}_g1/pdpriogo_p256_v3.{r}.json", "Y4": f"{j2}_g0/pdpriogo_p256_v3_kY4.{r}.json",
            "Y2": f"{j2}_g1/pdpriogo_p256_v3_kY2.{r}.json", "Y1": f"{j1}_g3/pdpriogo_p256_v3_kY1.{r}.json"}
    D = {k: load(f"{R}/{p}") for k, p in arms.items()}
    T = {k: (vs / S.mean(v for _, v in x), ts / S.mean(t for t, _ in x)) for k, x in D.items()}
    T0 = T["pmoe"]
    for k, (a, b) in VD.items():
        T[k] = (T0[0] + a, T0[1] + b)
        rv, rl = T0[0] / T[k][0], T0[1] / T[k][1]
        D[k] = [(t * rl, v * rv) for t, v in D["pmoe"]]
    att = {k: sum(1 for t, v in x if t <= SLL and v <= SLV) / len(x) for k, x in D.items()}
    SC[sc] = dict(SLL=SLL, SLV=SLV, D=D, T=T, att=att)
    print(f"({sc}) SLO TTFT {SLL:.0f} / TPOT {SLV:.1f} ms")
    print("  1. model check: arm, measured attainment, predicted from k=inf requests + arm T (dPass / N)")
    b = D["pmoe"]; N = len(b)
    for k in ("Y4", "Y2", "Y1"):
        pr = att["pmoe"] + dpass(b, SLV, SLL, T0[0], T0[1], T[k][0] - T0[0], T[k][1] - T0[1]) / N
        print(f"     {k}: measured {att[k]:.3f}  predicted {pr:.3f}  (T_v {T[k][0]:.3f} T_l {T[k][1]:.3f}; k=inf {T0[0]:.3f} {T0[1]:.3f})")
    print("     attainment by rung: " + ", ".join(f"{k} {att[k]:.3f}" + ("*" if k in VD else "") for k in LADX) + "   (* = re-timed, 推論)")


def run_x1(sc_seq, seed, k=2.0, eps=0.0005, nwin=4000):
    rnd = random.Random(seed); c = X1(len(LADX), OX, k=k, eps=eps); dw = []
    for t in range(nwin):
        s = SC[sc_seq(t)]; rung = LADX[c.cur]; tv, tl = s["T"][rung]
        pop = s["D"][LADX[c.i]]   # requests served at the committed rung (not the probe rung)
        c.observe(tv + rnd.gauss(0, SDV), tl + rnd.gauss(0, SDL), pop, s["SLV"], s["SLL"])
        dw.append((sc_seq(t), LADX[c.cur]))
    return dw, c


def run_es9(sc_seq, seed, nwin=4000):
    """ES9-D as in rev_eval (weights D at the current rung's requests, updated when not probing: the pyhook44 'parked' rule)."""
    rnd = random.Random(seed)
    vfin = dict(VERSIONS["v5.1"]); vfin.update(jump=1.2, seq=True, hk=6.0)
    LAD = ["Y1", "Y2", "Y4", "pmoe", "V1", "V2"]; O = 3

    class C(ES9):
        def _changed(self, ww): return self.lastw is None

    def dens(sc, rung, H=0.2):
        s = SC[sc]; x = s["D"][rung]; n = len(x); Tv, Tl = s["T"][rung]
        a = (sum(1 for t, v in x if t <= s["SLL"] and s["SLV"] / (1 + H) < v <= s["SLV"]) + 1) / n / math.log(1 + H)
        b = (sum(1 for t, v in x if v <= s["SLV"] and s["SLL"] / (1 + H) < t <= s["SLL"]) + 1) / n / math.log(1 + H)
        return (a / Tv, b / Tl)
    w = dens(sc_seq(0), "pmoe")
    sig = math.sqrt((w[0] * SDV) ** 2 + (w[1] * SDL) ** 2)
    c = C(len(LAD), origin=O, sig=sig, eps=0.0005, wtol=0.0, jlow=True, abort="B0", dgate=True, **vfin)
    c.setting(w); dw = []
    for t in range(nwin):
        sc = sc_seq(t); rung = LAD[c.cur]
        if c.cand is None:
            w = dens(sc, rung)
        tv, tl = SC[sc]["T"][rung]
        c.observe(w, tv + rnd.gauss(0, SDV), tl + rnd.gauss(0, SDL)); c.setting(w)
        dw.append((sc, LAD[c.cur]))
    return dw


def summ(dws, phase=None):
    cnt = collections.Counter(); a = []
    for dw in dws:
        sel = [(s, r) for s, r in dw if phase is None or s == phase]
        cnt.update(r for _, r in sel)
        a.append(S.mean(SC[s]["att"][r] for s, r in sel))
    tot = sum(cnt.values())
    return {k: round(100 * cnt[k] / tot, 1) for k in LADX if cnt[k]}, S.mean(a), (min(a), max(a))


print("2. steady state, 5 seeds x 4000 windows: dwell %, projected attainment (mean, min..max over seeds)")
for sc in ("a", "c"):
    s = SC[sc]; lo = s["att"]["pmoe"]; hi = max(s["att"].values())
    rx = [run_x1(lambda t: sc, sd) for sd in SEEDS]; x1 = [r[0] for r in rx]; e9 = [run_es9(lambda t: sc, sd) for sd in SEEDS]
    print(f"  ({sc}) X1 load-change resets per seed {[r[1].resets for r in rx]}, probes {[r[1].probes for r in rx]}")
    for nm, dws in (("X1", x1), ("ES9-D", e9)):
        d, m, rg = summ(dws)
        print(f"  ({sc}) {nm:6s} attain {m:.3f} [{rg[0]:.3f}..{rg[1]:.3f}]  (lower bound k=inf {lo:.3f}, best arm {hi:.3f})  dwell {d}")
print("3. switch (a) -> (c) at window 3000, 5 seeds")
for nm, fn in (("X1", lambda sd: run_x1(lambda t: "a" if t < 3000 else "c", sd, nwin=6000)[0]),
               ("ES9-D", lambda sd: run_es9(lambda t: "a" if t < 3000 else "c", sd, nwin=6000))):
    dws = [fn(sd) for sd in SEEDS]
    back = []
    for dw in dws:
        b = next((i for i, (s, r) in enumerate(dw[3000:]) if r not in ("Y1", "Y2", "Y4")), None); back.append(b)
    d1, m1, _ = summ(dws, "a"); d2, m2, _ = summ(dws, "c")
    print(f"  {nm:6s} phase (a) attain {m1:.3f} dwell {d1}")
    print(f"  {nm:6s} phase (c) attain {m2:.3f} dwell {d2}; windows to leave Y after the switch {back}")
print("4. X1 sensitivity (steady state, 5 seeds): k, eps -> projected attainment (a) / (c), probes per 1000 windows")
for k in (1.5, 2.0, 3.0):
    for eps in (0.0005, 0.005):
        out = []
        for sc in ("a", "c"):
            rs = [run_x1(lambda t: sc, sd, k=k, eps=eps) for sd in SEEDS]
            _, m, _ = summ([r[0] for r in rs]); pr = S.mean(r[1].probes for r in rs) / 4
            out.append(f"({sc}) {m:.3f} probes/1k {pr:.1f}")
        print(f"  k {k} eps {eps}: " + "  ".join(out))
