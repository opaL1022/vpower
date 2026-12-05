"""Offline check of the reverse (decode-yield) rungs against the existing same-node evidence (12-05; 0 SU).
usage: rev_eval.py <results/a0 dir> <ctrl_dir (src/pd)>
Data: 852615 / 852616 (hgpn027, same node): pd_prio_go k=inf, Y4, Y2, Y1 and Z (decode paused while a prefill is in flight) at
(a) 13 req/s and (c) 4 req/s, 1,000 requests each; SLO = 7.5 x the same job's mixed4096 solo (SCOREBOARD v1).
Per arm, from the bench (trimmed 10% head / tail as in the 12-04 reread):
  T_v(wall) = TPOT_solo / mean TPOT      -- what pyhook44's T_v measures (yield gaps in the denominator)
  T_v(busy) = T_v at k=inf               -- what pyhook43's busy-time T_v would show (yield gaps invisible; approximation)
  T_l       = TTFT_solo / mean TTFT      -- queueing included, so it overstates the busy-time T_l gain; shown also with the
                                            ln-gain halved (sensitivity)
Weights, fixed at the k=inf arm (the origin): W1 = mean latency / SLO (the A2 fix); D = attainment sensitivity (share of passing
requests within 20% below that side's SLO per unit ln-latency + one request's worth, / T at origin).
Then a controller simulation: ES9 with the directional gate on the ladder [Y1, Y2, Y4, pmoe, V1, V2] (origin pmoe), per-window
T = arm T + Gaussian noise (sd of 972208's clean origin windows: T_v 0.085, T_l 0.054); the victim-side rungs V1 / V2 use the
972208 (a) paired deltas of pm85 / part (placeholder in (c): no (c) measurement exists). 4,000 windows, 5 seeds.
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
import os
H = float(os.environ.get("REV_H", "0.2"))   # band below the SLO (sensitivity: 0.1 / 0.2 / 0.3)
SIM = {}
for sc, (j1, j2, r) in CASES.items():
    ts, vs = solo(f"{R}/{j1}_g0/mixed4096_p256_v3.solo.json"); SLL, SLV = 7.5 * ts, 7.5 * vs
    arms = {"inf": f"{j1}_g1/pdpriogo_p256_v3.{r}.json", "Y4": f"{j2}_g0/pdpriogo_p256_v3_kY4.{r}.json",
            "Y2": f"{j2}_g1/pdpriogo_p256_v3_kY2.{r}.json", "Y1": f"{j1}_g3/pdpriogo_p256_v3_kY1.{r}.json",
            "Z": f"{j1}_g2/pdpriogo_p256_v3_kZ.{r}.json"}
    D = {k: load(f"{R}/{p}") for k, p in arms.items()}
    b = D["inf"]; N = len(b)
    Lm = S.mean(t for t, _ in b); Vm = S.mean(v for _, v in b)
    Tv0, Tl0 = vs / Vm, ts / Lm
    w1 = (Vm / SLV, Lm / SLL)
    dv = (sum(1 for t, v in b if t <= SLL and SLV / (1 + H) < v <= SLV) + 1) / N / math.log(1 + H)
    dl = (sum(1 for t, v in b if v <= SLV and SLL / (1 + H) < t <= SLL) + 1) / N / math.log(1 + H)
    wd = (dv / Tv0, dl / Tl0)

    def dens_w(x, Tv_, Tl_):
        n_ = len(x)
        a_ = (sum(1 for t, v in x if t <= SLL and SLV / (1 + H) < v <= SLV) + 1) / n_ / math.log(1 + H)
        b_ = (sum(1 for t, v in x if v <= SLV and SLL / (1 + H) < t <= SLL) + 1) / n_ / math.log(1 + H)
        return (a_ / Tv_, b_ / Tl_)
    print(f"({sc}) SLO TTFT {SLL:.0f} ms / TPOT {SLV:.1f} ms; W1 {tuple(round(x, 3) for x in w1)}; D {tuple(round(x, 3) for x in wd)}")
    print("   arm  attain  TTFT  TPOT | dJ W1 wall | dJ D wall | dJ D busy | dJ D wall, T_l gain halved")
    T = {}
    for k, x in D.items():
        L = S.mean(t for t, _ in x); V = S.mean(v for _, v in x)
        Tv, Tl = vs / V, ts / L; T[k] = (Tv, Tl)
        att = sum(1 for t, v in x if t <= SLL and v <= SLV) / len(x)
        j1w = w1[0] * (Tv - Tv0) + w1[1] * (Tl - Tl0)
        jdw = wd[0] * (Tv - Tv0) + wd[1] * (Tl - Tl0)
        jdb = wd[1] * (Tl - Tl0)
        jdh = wd[0] * (Tv - Tv0) + wd[1] * (Tl0 * math.exp(0.5 * math.log(Tl / Tl0)) - Tl0)
        print(f"   {k:4s} {att:6.3f} {L:5.0f} {V:5.2f} | {j1w:+.4f}    | {jdw:+.4f}   | {jdb:+.4f}   | {jdh:+.4f}")
    # controller simulation
    vd = {"V1": (0.060, -0.074), "V2": (0.088, -0.109)}
    LAD = ["Y1", "Y2", "Y4", "pmoe", "V1", "V2"]; O = 3
    Tr = {"Y1": T["Y1"], "Y2": T["Y2"], "Y4": T["Y4"], "pmoe": T["inf"],
          "V1": (T["inf"][0] + vd["V1"][0], T["inf"][1] + vd["V1"][1]), "V2": (T["inf"][0] + vd["V2"][0], T["inf"][1] + vd["V2"][1])}
    for wn, w in (("W1", w1), ("D", wd)):
        dw = collections.Counter()
        for seed in range(5):
            rnd = random.Random(seed)
            vfin = dict(VERSIONS["v5.1"]); vfin.update(jump=1.2, seq=True, hk=6.0)

            class C(ES9):
                def _changed(self, ww): return self.lastw is None
            # sig: the J noise of this weight vector at the window T noise (the controller's sig is in J units)
            sig = math.sqrt((w[0] * 0.085) ** 2 + (w[1] * 0.054) ** 2)
            c = C(len(LAD), origin=O, sig=sig, eps=0.0005, wtol=0.0, jlow=True, abort="B0", dgate=True, **vfin)
            c.setting(w)
            for _ in range(4000):
                tv, tl = Tr[LAD[c.cur]]
                c.observe(w, tv + rnd.gauss(0, 0.085), tl + rnd.gauss(0, 0.054)); c.setting(w)
                dw[LAD[c.cur]] += 1
        tot = sum(dw.values())
        print(f"   sim {wn}: dwell % " + ", ".join(f"{k} {100 * dw[k] / tot:.1f}" for k in LAD))
    # per-arm D weights (the weights the hook would compute while that rung is in effect) for the switch simulation
    SIM[sc] = dict(Tr=Tr, w={k: dens_w(D[a], *T[a]) for k, a in (("Y1", "Y1"), ("Y2", "Y2"), ("Y4", "Y4"), ("pmoe", "inf"))},
                   LAD=LAD, O=O)

# switch simulation: (a)-like for 3000 windows, then (c)-like for 3000 windows. Weights D:
#  "frozen"  -- updated only in windows at the origin while not probing (pyhook44 as drafted): parked on Y1, they stay (a)'s;
#  "parked"  -- also updated while parked on a non-origin rung (not probing), from the current truth at that rung.
print("switch (a) -> (c) at window 3000, weights D, 5 seeds:")
vfin = dict(VERSIONS["v5.1"]); vfin.update(jump=1.2, seq=True, hk=6.0)
for mode in ("frozen", "parked"):
    res = []
    for seed in range(5):
        rnd = random.Random(seed)

        class C(ES9):
            def _changed(self, ww): return self.lastw is None
        LAD = SIM["a"]["LAD"]; O = SIM["a"]["O"]
        w = SIM["a"]["w"]["pmoe"]
        c = C(len(LAD), origin=O, sig=0.05, eps=0.0005, wtol=0.0, jlow=True, abort="B0", dgate=True, **vfin)
        c.setting(w); dw2 = collections.Counter(); back = None
        for t in range(6000):
            sc = "a" if t < 3000 else "c"; S_ = SIM[sc]; rung = LAD[c.cur]
            if c.cand is None and (c.cur == O or mode == "parked"):
                w = S_["w"].get(rung, S_["w"]["pmoe"])
            tv, tl = S_["Tr"][rung]
            c.observe(w, tv + rnd.gauss(0, 0.085), tl + rnd.gauss(0, 0.054)); c.setting(w)
            if t >= 3000:
                dw2[LAD[c.cur]] += 1
                if back is None and LAD[c.cur] not in ("Y1", "Y2", "Y4"):
                    back = t - 3000
        tot = sum(dw2.values())
        res.append((back, {k: round(100 * dw2[k] / tot, 1) for k in LAD if dw2[k]}))
    print(f"   {mode}: windows until it leaves the Y rungs after the switch / phase-2 dwell %: {res}")
