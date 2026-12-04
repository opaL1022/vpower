"""bwa_g2b_replay.py -- 0-SU replay of "the end of the ladder is never reached" (pd/MEASURE.md "BWA 梯子末端", 2026-12-05).
Truth = G2b 971569: per pair and rep, the fixed-rung means (g2fix) and the static-partition arm (g2arm "part"); noise + drift = the two
full-length contention traces of the same pair and rep (g2cont, ~198 windows of 10 ms each). Setting r at window k reads
cont[k] + (fix[r] - fix[contention]); after a setting change the window reads 0.3 x old + 0.7 x new (gpu_like lag, as bwa_v42_replay).
Weights eq, Dhi, sw200 (20 windows per half period), fb (as bwa_v42_replay gpu_like). Controller v5.1 (= v5+lag), eps 0.0005.
Schemes (rules otherwise unchanged):
  v51o : original ladder (G2 order)                         v51L : G2b long ladder, sorted by fixed T_v (as run on the GPU)
  a    : canonical long ladder (no sorting) + "part" appended as the last rung
  a_s  : long ladder + part, sorted by fixed T_v (to see whether the T_v sort is what scrambles moe|stream)
  b    : two axes around contention (ES5 origin): low side = SM axis (pmoe: pm@92, pm@64s, pm@40, part; stream: part), high side =
         bandwidth axis (caps, then Y for stream). One step either way from contention tries each axis.
  b2   : (b) with the axes swapped for pmoe (SM axis + part on the high side, i.e. at the victim-protection jump end); stream = (b)
  c    : ladder of (a) + far jump (ES5 far=True)
Per cell: gain vs contention (mean of the 2 traces), lower bound gain >= -max(nf, eps) with nf = the 971569 noise floor of the same cell
(v51L row of its ybw_an.txt), retention vs the oracle over ALL settings (long ladder + part) and vs the scheme's own best rung,
convergence = first window at which the committed setting is within 0.5 % (truth J) of the scheme's best rung (constant weights).
Also: episodes of 4 traces (~800 windows) to separate "too slow" from "cannot reach". usage: python bwa_g2b_replay.py [--long]
"""
import argparse, json, math, re, statistics as st, sys, os
from collections import defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bwa_ctrl import ES41, VERSIONS
from bwa_ctrl2 import ES5
R0 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../results/yld/yk17_971569")
EPS = 0.0005; LAGF = 0.3
V51 = VERSIONS.get("v5.1", VERSIONS["v5+lag"])
R = [json.loads(l) for l in open(f"{R0}/ybw.jsonl")]
cal = next(r for r in R if r.get("kind") == "g2cal"); VAL = cal["victims"]; FAMO, FAML = cal["famo"], cal["faml"]
def mean2(recs, i): g = [a for a in recs[2:] if a[4] is not None and a[5] is not None and not a[9]]; return st.mean(a[i] for a in g)
FIX = defaultdict(dict); CONT = defaultdict(list); LAD = {}
for r in R:
    key = (r.get("rep"), r.get("victim"), r.get("fam"))
    if r.get("kind") == "g2fix": FIX[key][r["load"]] = (mean2(r["recs"], 4), mean2(r["recs"], 5))
    if r.get("kind") == "g2arm" and r["arm"] == "part": FIX[key]["part"] = (mean2(r["recs"], 4), mean2(r["recs"], 5))
    if r.get("kind") == "g2cont": CONT[key].append([(a[4], a[5]) for a in r["recs"] if a[4] is not None and a[5] is not None and not a[9]])
    if r.get("kind") == "g2lad": LAD[key] = r["long"]
NF = {}
for l in open(f"{R0}/ybw_an.txt"):
    m = re.match(r"\s+rep (\d) (\S+)\s*\|(\S+)\s+v51L\s+(\S+)\s+gain\s+(\S+)% \[nf (\S+)%\]", l)
    if m: NF[(int(m[1]), m[2], m[3], m[4])] = float(m[6]) / 100
# fb cells of the fixed / partition arms are not printed per row in ybw_an; fall back to the eq noise floor of the cell
def ladder(scheme, key):
    rep, v, fam = key; F = FIX[key]
    canon = FAML[fam] + ["part"]
    if scheme == "v51o": return FAMO[fam], 0
    if scheme == "v51L": return LAD[key], 0
    if scheme in ("a", "c"): return canon, 0
    if scheme == "a_s": return [canon[0]] + sorted(canon[1:], key=lambda x: F[x][0]), 0
    if scheme == "b":
        low = (["pm@92", "pm@64s", "pm@40", "part"] if fam == "pmoe" else ["part"])
        high = [x for x in FAML[fam][1:] if x not in low]
        lad = list(reversed(low)) + [FAML[fam][0]] + high
        return lad, len(low)
    if scheme == "b2":                       # (b) with the axes swapped for pmoe: SM axis on the high side (the jump end), caps low
        if fam != "pmoe": return ladder("b", key)
        low = FAMO[fam][1:]; high = ["pm@92", "pm@64s", "pm@40", "part"]
        return list(reversed(low)) + [FAML[fam][0]] + high, len(low)
    raise ValueError(scheme)
def mkctrl(scheme, n, o, sig, wk):
    kw = dict(sig=sig, eps=EPS, wtol=(0.25 if wk == "fb" else 0.0), **V51)
    if scheme in ("v51o", "v51L", "a", "a_s"): return ES41(n, **kw)
    return ES5(n, origin=o, far=(scheme == "c"), **kw)
def wseq(kind, n):
    if kind == "eq": return [(1.0, 1.0)] * n
    if kind == "Dhi": return [(1.0, 0.2)] * n
    if kind == "sw200": return [((1.0, 0.2) if (k // 20) % 2 == 0 else (0.2, 1.0)) for k in range(n)]
    return None
def run(scheme, key, tr, wk):
    rep, v, fam = key; F = FIX[key]; lad, o = ladder(scheme, key); n = len(lad); c0 = FAML[fam][0]; va = VAL[v]
    dl = {x: (F[x][0] - F[c0][0], F[x][1] - F[c0][1]) for x in lad}
    sig = max(0.01, st.pstdev([a + b for a, b in tr]) / math.sqrt(2))
    c = mkctrl(scheme, n, o, sig, wk); ws = wseq(wk, len(tr)); lat = va / 0.35; pr = o
    mean_tv0 = st.mean(a for a, _ in tr); wy_fb = (1 / (2 * mean_tv0), 1.0)
    outj = []; outc = []; conv = None
    W = ws if wk != "fb" else [wy_fb] * len(tr)
    Jfix = {x: st.mean(w[0] * (F[x][0]) + w[1] * (F[x][1]) for w in W) for x in F}      # truth J of every setting (pair means)
    best_own = max(lad, key=lambda x: Jfix[x])
    for k, x in enumerate(tr):
        w = (lat / (2 * va), 1.0) if wk == "fb" else ws[k]
        r = c.setting(w); nm = lad[r]
        if r != pr: tv = x[0] + (1 - LAGF) * dl[nm][0] + LAGF * dl[lad[pr]][0]; tl = x[1] + (1 - LAGF) * dl[nm][1] + LAGF * dl[lad[pr]][1]
        else: tv, tl = x[0] + dl[nm][0], x[1] + dl[nm][1]
        pr = r; c.observe(w, tv, tl)
        lat = 0.7 * lat + 0.3 * (va / tv)
        wy = wy_fb if wk == "fb" else w
        outj.append(wy[0] * tv + wy[1] * tl); outc.append(wy[0] * x[0] + wy[1] * x[1])
        if conv is None and c.cand is None and Jfix[lad[c.i]] >= Jfix[best_own] * (1 - 0.005) and wk in ("eq", "Dhi"): conv = k + 1
    gain = sum(outj) / sum(outc) - 1
    og_all = max(Jfix.values()) / Jfix[c0] - 1; og_own = Jfix[best_own] / Jfix[c0] - 1
    return gain, og_all, og_own, conv, getattr(c, "fars", 0), best_own
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--long", action="store_true"); a = ap.parse_args()
    SCH = ["v51o", "v51L", "a", "a_s", "b", "b2", "c"]; WK = ["eq", "Dhi", "sw200", "fb"]
    print(f"# bwa_g2b_replay on 971569 ({'4-trace episodes' if a.long else '1-trace episodes, ~198 windows'}); eps {EPS}; lag {LAGF}")
    # sanity: ES5(origin 0, far False) == ES41 on the same inputs
    key0 = sorted(CONT)[0]; tr0 = CONT[key0][0]
    s1 = []; s2 = []
    for name, sink in (("es41", s1), ("es5", s2)):
        c = ES41(8, sig=0.02, eps=EPS, **V51) if name == "es41" else ES5(8, origin=0, far=False, sig=0.02, eps=EPS, **V51)
        for k, x in enumerate(tr0):
            r = c.setting((1.0, 1.0)); sink.append(r); c.observe((1.0, 1.0), x[0] + 0.01 * r, x[1] - 0.005 * r * (k % 3))
    print(f"# ES5(origin 0, far off) == ES41 on a trace: {s1 == s2}")
    RES = defaultdict(list)
    for key in sorted(CONT):
        rep, v, fam = key
        trs = CONT[key] if not a.long else [CONT[key][0] + CONT[key][1] + CONT[key][0] + CONT[key][1]]
        for sch in SCH:
            for wk in WK:
                xs = [run(sch, key, tr, wk) for tr in trs]
                g = st.mean(x[0] for x in xs); nf = NF.get((rep, v, fam, wk), NF.get((rep, v, fam, "eq"), 0.0))
                RES[(sch, v, fam, wk)].append(dict(gain=g, nf=nf, og_all=xs[0][1], og_own=xs[0][2], conv=[x[3] for x in xs], fars=sum(x[4] for x in xs),
                                                   best=xs[0][5], ok=g >= -max(nf, EPS)))
    for wk in ("eq", "Dhi", "sw200", "fb"):
        print(f"\n== weights {wk}: gain (mean of reps) | retention vs oracle over all settings | vs own best rung | lower bound fails | convergence (windows)")
        print("| pair | oracle all (best) | " + " | ".join(SCH) + " |")
        print("|--|--|" + "--|" * len(SCH))
        for v in ("s8x4", "v6_128", "moe_128"):
            for fam in ("stream", "pmoe"):
                xs0 = RES[("a", v, fam, wk)]
                if not xs0: continue
                oa = st.mean(x["og_all"] for x in xs0)
                cells = []
                for sch in SCH:
                    xs = RES[(sch, v, fam, wk)]
                    g = st.mean(x["gain"] for x in xs); oo = st.mean(x["og_own"] for x in xs)
                    ra = g / oa if oa > 0.005 else float("nan"); ro = g / oo if oo > 0.005 else float("nan")
                    fails = sum(1 for x in xs if not x["ok"])
                    cv = [c for x in xs for c in x["conv"]]; cvs = ("—" if wk not in ("eq", "Dhi") else
                                                                  (f"{st.median([c for c in cv if c]):.0f}" if any(cv) else "never") + (f" ({sum(1 for c in cv if not c)} never)" if any(c is None for c in cv) and any(cv) else ""))
                    cells.append(f"{g * 100:+.2f}% r{ra:.2f}/{ro:.2f} f{fails} c{cvs}")
                best = xs0[0]["best"]
                print(f"| {v}｜{fam} | {oa * 100:+.2f}% | " + " | ".join(cells) + " |")
    print("\n== totals per scheme: lower-bound fails (cells x reps) / median retention vs oracle-all (cells with oracle > 0.5 %) / far jumps")
    for sch in SCH:
        xs = [x for k, l in RES.items() if k[0] == sch for x in l]
        rets = [x["gain"] / x["og_all"] for x in xs if x["og_all"] > 0.005]
        reteq = [x["gain"] / x["og_all"] for k, l in RES.items() if k[0] == sch and k[3] in ("eq", "Dhi") for x in l if x["og_all"] > 0.005]
        print(f"   {sch:5s}: fails {sum(1 for x in xs if not x['ok'])}/{len(xs)}  retention median {st.median(rets):.2f} (eq+Dhi {st.median(reteq):.2f})  far jumps {sum(x['fars'] for x in xs)}"
              + "".join(f"\n          FAIL {k[1]}|{k[2]} {k[3]} gain {x['gain'] * 100:+.2f}% nf {x['nf'] * 100:.2f}%" for k, l in RES.items() if k[0] == sch for x in l if not x["ok"]))
    print("\n== moe_128|stream at eq (the T_v-sort scramble): gain per scheme and rep")
    for sch in SCH: print(f"   {sch:5s}: " + ", ".join(f"{x['gain'] * 100:+.2f}%" for x in RES[(sch, 'moe_128', 'stream', 'eq')]) + f"  ladder {ladder(sch, (0, 'moe_128', 'stream'))[0]}")
if __name__ == "__main__":
    main()
