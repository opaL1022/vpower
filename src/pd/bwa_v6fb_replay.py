"""bwa_v6fb_replay.py -- 0-SU analysis of the v6|pmoe fb gap under weight definition (A) (pd/MEASURE.md "BWA v6 pmoe fb 缺口").
Harness, truths (6 per pair) and GPU-measured transient from bwa_trans_replay.py; controller = G2d final (abort B0).
Candidates (analysis only, not adopted):
  final : (2c) ladder [part, pm@64s, pm@92, pmoe, caps..., pm@40], origin 3
  C1    : ladder only -- part next to contention on the SM axis: [pm@64s, pm@92, part, pmoe, caps..., pm@40], origin 3
  C2    : rule only -- R3 symmetric (bwa_ctrl5.ES8 jlow): w_l >= 1.2 w_v beta -> first probe = rung 0 (part in the (2c) ladder)
  C1+C2 : both (rung 0 is then pm@64s, so C2 jumps to pm@64s -- shows the two do not compose)
usage: python bwa_v6fb_replay.py"""
import math, random, statistics as st, sys, os
from collections import defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bwa_trans_replay as T
G = T.G
from bwa_ctrl5 import ES8
def ladder(var, key):
    fam = key[3]; lad, o = G.ladder("end", key)
    if fam != "pmoe" or var in ("final", "C2"): return lad, o
    c0 = G.FAML[fam][0]; caps = G.CAPS(fam)
    return ["pm@64s", "pm@92", "part", c0] + caps + ["pm@40"], 3
def run(var, key, tr, wk, rng):
    jid, rep, v, fam = key; F = G.FIX[key]; c0 = G.FAML[fam][0]; va = G.VAL[v]
    lad, o = ladder(var, key); n = len(lad); dl = {x: (F[x][0] - F[c0][0], F[x][1] - F[c0][1]) for x in lad}
    sig = max(0.01, st.pstdev([a + b for a, b in tr]) / math.sqrt(2))
    kw = dict(G.V51); kw.update(jump=1.2, seq=True, hk=6.0)
    c = ES8(n, origin=o, sig=sig, eps=0.0005, wtol=0.0, jlow=var in ("C2", "C1+C2"), **kw); c._changed = (lambda w, c=c: c.lastw is None)
    mean_tv0 = st.mean(a for a, _ in tr); wfb = (1 / (2 * mean_tv0), 1.0)
    W = {"eq": (1.0, 1.0), "Dhi": (1.0, 0.2), "Phi": (0.2, 1.0), "fb": wfb}[wk]
    Jfix = {x: W[0] * F[x][0] + W[1] * F[x][1] for x in F if x != "pm@64c"}
    latw = va / tr[0][0]; pr = o; prev_old = o; since = 99; outj = []; outc = []; visited = set()
    for k, x in enumerate(tr):
        w = (latw / (2 * va), 1.0) if wk == "fb" else W
        r = c.setting(w); nm = lad[r]; visited.add(nm)
        if r != pr: prev_old = pr; since = 1
        else: since += 1
        if since <= 3:
            lam = T.LAM[since]; e = rng.choice(T.RES[since]); A_ = dl[lad[prev_old]]
            tv = x[0] + dl[nm][0] + lam[0] * (A_[0] - dl[nm][0]) + e[0]; tl = x[1] + dl[nm][1] + lam[1] * (A_[1] - dl[nm][1]) + e[1]
        else: tv, tl = x[0] + dl[nm][0], x[1] + dl[nm][1]
        clean = (r == o and pr == o); pr = r; c.observe(w, tv, tl)
        if clean and k: latw = 0.7 * latw + 0.3 * (va / tv)
        outj.append(W[0] * tv + W[1] * tl); outc.append(W[0] * x[0] + W[1] * x[1])
    return sum(outj) / sum(outc) - 1, max(Jfix.values()) / Jfix[c0] - 1, "part" in visited
VARS = ["final", "C1", "C2", "C1+C2"]; WKS = ["eq", "Dhi", "Phi", "fb"]
RESU = defaultdict(list)
for key in sorted(G.CONT):
    jid, rep, v, fam = key
    for var in VARS:
        for wk in WKS:
            nf = G.NF.get((jid, rep, v, fam, wk), G.NF.get((jid, rep, v, fam, "eq"), 0.0))
            for ti, tr in enumerate(G.CONT[key]):
                for s in range(8):
                    g, og, vp = run(var, key, tr, wk, random.Random(hash((key, ti, s, wk)) & 0xffffffff))
                    RESU[(var, wk)].append(dict(v=v, fam=fam, g=g, og=og, ok=g >= -max(nf, 0.0005), vp=vp))
print("| variant | v6|pmoe fb gain (oracle) | reached part | retention eq | Dhi | fb | all median／mean | fail rate eq/Dhi/Phi/fb | pmoe pairs eq gain s8x4 / v6 / moe |")
print("|--|--|--|--|--|--|--|--|--|")
for var in VARS:
    L = [x for x in RESU[(var, "fb")] if x["v"] == "v6_128" and x["fam"] == "pmoe"]
    def ret(wks):
        rr = [x["g"] / x["og"] for wk in wks for x in RESU[(var, wk)] if x["og"] > 0.005]; return st.median(rr), st.mean(rr)
    fr = [sum(1 for x in RESU[(var, wk)] if not x["ok"]) / len(RESU[(var, wk)]) for wk in WKS]
    peq = [st.mean(x["g"] for x in RESU[(var, "eq")] if x["v"] == vv and x["fam"] == "pmoe") for vv in ("s8x4", "v6_128", "moe_128")]
    a = ret(("eq", "Dhi", "fb"))
    print(f"| {var} | {st.mean(x['g'] for x in L) * 100:+.2f}% ({st.mean(x['og'] for x in L) * 100:+.1f}%) | {sum(x['vp'] for x in L) / len(L) * 100:.0f}% | "
          f"{ret(('eq',))[0]:.2f} | {ret(('Dhi',))[0]:.2f} | {ret(('fb',))[0]:.2f} | {a[0]:.2f}／{a[1]:.2f} | " + "/".join(f"{f * 100:.1f}%" for f in fr)
          + " | " + " / ".join(f"{p * 100:+.2f}" for p in peq) + " |")
print("\n== fb mean gain per pair")
for v, fam in G.PAIRS:
    print(f"   {v}|{fam}: " + "  ".join(f"{var} {st.mean(x['g'] for x in RESU[(var, 'fb')] if x['v'] == v and x['fam'] == fam) * 100:+.2f}" for var in VARS))
