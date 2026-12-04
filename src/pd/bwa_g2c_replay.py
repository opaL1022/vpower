"""bwa_g2c_replay.py -- 0-SU replay of the Dhi pmoe weakness of scheme (b) (pd/MEASURE.md "BWA Dhi pmoe 回放", 2026-12-05).
Truth = G2b 971569 + G2c 971669 (2 reps each = 4 truths per pair): per pair and rep, the fixed-rung means (g2fix; part = g2arm "part" in
971569, g2fix "part" in 971669) and the two contention traces (g2cont) as noise + drift, exactly as bwa_g2b_replay.py (setting r at
window k reads cont[k] + (fix[r] - fix[contention]); lag 0.3 old + 0.7 new). Controller v5.1 (v5+lag), eps 0.0005; weights eq, Dhi, fb.
Observation behind the schemes: at Dhi the best pmoe rung is pm@40 (SM axis), but the SM-axis end of the (b) ladder is "part", which is
weak at Dhi for pmoe (its T_v is low for moe/v6); the jump goes to n-1 = pm40 (bandwidth-axis end).
Schemes (ladders written for pmoe; for stream every scheme uses the (b) stream ladder [part, inf, caps, Y], origin 1):
  v51L : reference, ES41 on the T_v-sorted long ladder (as on the GPU)
  b    : ES5, ladder [part, pm@40, pm@64s, pm@92, pmoe, pm85, pm70, pm55, pm40], origin 4 (as on the GPU in 971669)
  -- (1) jump target = the ladder end with the higher prior J (prior = the OTHER job's fixed-rung means of the same pair: no leakage)
  j1   : (1) on the (b) ladder
  j1s  : (1) on the (2a) ladder
  -- (2) no rule change, ladder only
  s    : (2a) SM axis ordered by victim protection, part next to contention: [pm@40, pm@64s, pm@92, part, pmoe, caps...], origin 4
  sw   : (2b) axes swapped: [pm40, pm55, pm70, pm85, pmoe, part, pm@92, pm@64s, pm@40], origin 4 (jump end = pm@40)
  end  : (2c) the strongest SM rung appended after the bandwidth-axis end: [part, pm@64s, pm@92, pmoe, caps..., pm40, pm@40], origin 3
  -- (3) after the jump, if the jump probe or the next probe fails, probe the other ladder end once
  alt  : (3) on the (b) ladder        alts : (3) on the (2a) ladder
  jany : reference only: jump to the rung with the highest prior J (not proposed: needs a full prior table)
Reports gain (mean over the 4 truths x 2 traces), retention vs the oracle over all settings, lower-bound fails (gain >= -max(nf, eps),
nf = the cell's noise floor in its job's ybw_an v51L row, eq row for fb), convergence windows (eq/Dhi). Also replay-vs-GPU for b on
971669. usage: python bwa_g2c_replay.py [--long]
"""
import argparse, json, math, re, statistics as st, sys, os
from collections import defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bwa_ctrl import ES41, VERSIONS
from bwa_ctrl2 import ES5
from bwa_ctrl3 import ES6
RD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../results/yld")
JOBS = {"971569": "yk17_971569", "971669": "yk18_971669"}
EPS = 0.0005; LAGF = 0.3
V51 = VERSIONS.get("v5.1", VERSIONS["v5+lag"])
def mean2(recs, i): g = [a for a in recs[2:] if a[4] is not None and a[5] is not None and not a[9]]; return st.mean(a[i] for a in g)
FIX = defaultdict(dict); CONT = defaultdict(list); LAD = {}; NF = {}; GPU = defaultdict(list); VAL = FAMO = FAML = None
for jid, d in JOBS.items():
    for l in open(f"{RD}/{d}/ybw.jsonl"):
        r = json.loads(l); k = r.get("kind")
        if k == "g2cal" and VAL is None: VAL = r["victims"]; FAMO, FAML = r["famo"], r["faml"]
        key = (jid, r.get("rep"), r.get("victim"), r.get("fam"))
        if k == "g2fix": FIX[key][r["load"]] = (mean2(r["recs"], 4), mean2(r["recs"], 5))
        if k == "g2arm" and r.get("arm") == "part": FIX[key]["part"] = (mean2(r["recs"], 4), mean2(r["recs"], 5))
        if k == "g2cont": CONT[key].append([(a[4], a[5]) for a in r["recs"] if a[4] is not None and a[5] is not None and not a[9]])
        if k == "g2lad": LAD[key] = r["long"]
    for l in open(f"{RD}/{d}/ybw_an.txt"):
        m = re.match(r"\s+rep (\d) (\S+)\s*\|(\S+)\s+(v51L|b)\s+(\S+)\s+gain\s+(\S+)% \[nf (\S+)%\]", l)
        if m:
            if m[4] == "v51L": NF[(jid, int(m[1]), m[2], m[3], m[5])] = float(m[7]) / 100
            elif jid == "971669": GPU[(m[2], m[3], m[5])].append(float(m[6]) / 100)
if VAL is None:   # 971669 has no g2cal line of its own; take it from 971569
    pass
PRIOR = {}                                                   # (jid, v, fam) -> rung -> (Tv, Tl): mean over reps of the OTHER job
for jid in JOBS:
    oth = [j for j in JOBS if j != jid][0]
    for key in FIX:
        if key[0] != oth: continue
        acc = PRIOR.setdefault((jid, key[2], key[3]), defaultdict(list))
        for x, t in FIX[key].items(): acc[x].append(t)
PRIOR = {k: {x: (st.mean(a for a, _ in v), st.mean(b for _, b in v)) for x, v in d.items()} for k, d in PRIOR.items()}
CAPS = lambda fam: [x for x in FAML[fam][1:] if not x.startswith("pm@") and x != "part"]
def ladder(scheme, key):
    jid, rep, v, fam = key
    if scheme == "v51L": return LAD[key], 0
    if fam == "stream": return ["part"] + [FAML[fam][0]] + CAPS(fam), 1
    c0, caps = FAML[fam][0], CAPS(fam)
    if scheme in ("b", "j1", "alt", "jany"): low = ["pm@92", "pm@64s", "pm@40", "part"]; return list(reversed(low)) + [c0] + caps, len(low)
    if scheme in ("s", "j1s", "alts"): low = ["part", "pm@92", "pm@64s", "pm@40"]; return list(reversed(low)) + [c0] + caps, len(low)
    if scheme == "sw": return list(reversed(caps)) + [c0] + ["part", "pm@92", "pm@64s", "pm@40"], len(caps)
    if scheme == "end": low = ["pm@92", "pm@64s", "part"]; return list(reversed(low)) + [c0] + caps + ["pm@40"], len(low)
    raise ValueError(scheme)
def mkctrl(scheme, key, lad, o, sig, wk):
    kw = dict(sig=sig, eps=EPS, wtol=(0.25 if wk == "fb" else 0.0), **V51)
    if scheme == "v51L": return ES41(len(lad), **kw)
    if scheme in ("b", "s", "sw", "end"): return ES5(len(lad), origin=o, **kw)
    pr = PRIOR[(key[0], key[2], key[3])]; prior = [pr[x] for x in lad]
    if scheme in ("j1", "j1s"): return ES6(len(lad), origin=o, jt="prior", prior=prior, **kw)
    if scheme == "jany": return ES6(len(lad), origin=o, jt="prior_any", prior=prior, **kw)
    if scheme in ("alt", "alts"): return ES6(len(lad), origin=o, alt=True, **kw)
    raise ValueError(scheme)
def wseq(kind, n): return [(1.0, 1.0)] * n if kind == "eq" else [(1.0, 0.2)] * n
def run(scheme, key, tr, wk):
    jid, rep, v, fam = key; F = FIX[key]; lad, o = ladder(scheme, key); n = len(lad); c0 = FAML[fam][0]; va = VAL[v]
    dl = {x: (F[x][0] - F[c0][0], F[x][1] - F[c0][1]) for x in lad}
    sig = max(0.01, st.pstdev([a + b for a, b in tr]) / math.sqrt(2))
    c = mkctrl(scheme, key, lad, o, sig, wk); lat = va / 0.35; pr = o
    mean_tv0 = st.mean(a for a, _ in tr); wy_fb = (1 / (2 * mean_tv0), 1.0)
    W = wseq(wk, len(tr)) if wk != "fb" else [wy_fb] * len(tr)
    Jfix = {x: st.mean(w[0] * F[x][0] + w[1] * F[x][1] for w in W) for x in F if x != "pm@64c"}
    best_own = max(lad, key=lambda x: Jfix[x]); outj = []; outc = []; conv = None
    for k, x in enumerate(tr):
        w = (lat / (2 * va), 1.0) if wk == "fb" else W[k]
        r = c.setting(w); nm = lad[r]
        if r != pr: tv = x[0] + (1 - LAGF) * dl[nm][0] + LAGF * dl[lad[pr]][0]; tl = x[1] + (1 - LAGF) * dl[nm][1] + LAGF * dl[lad[pr]][1]
        else: tv, tl = x[0] + dl[nm][0], x[1] + dl[nm][1]
        pr = r; c.observe(w, tv, tl); lat = 0.7 * lat + 0.3 * (va / tv)
        wy = wy_fb if wk == "fb" else w
        outj.append(wy[0] * tv + wy[1] * tl); outc.append(wy[0] * x[0] + wy[1] * x[1])
        if conv is None and c.cand is None and Jfix[lad[c.i]] >= Jfix[best_own] * (1 - 0.005) and wk != "fb": conv = k + 1
    return sum(outj) / sum(outc) - 1, max(Jfix.values()) / Jfix[c0] - 1, conv, getattr(c, "alts", 0)
SCH = ["v51L", "b", "j1", "j1s", "s", "sw", "end", "alt", "alts", "jany"]; WK = ["eq", "Dhi", "fb"]
PAIRS = [(v, f) for v in ("s8x4", "v6_128", "moe_128") for f in ("stream", "pmoe")]
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--long", action="store_true"); a = ap.parse_args()
    print(f"# bwa_g2c_replay on 971569 + 971669 ({'4-trace episodes' if a.long else '1-trace episodes'}); eps {EPS}; lag {LAGF}")
    key0 = sorted(CONT)[0]; tr0 = CONT[key0][0]; s1, s2 = [], []
    for nm_, sink in (("es5", s1), ("es6", s2)):
        c = ES5(9, origin=4, sig=0.02, eps=EPS, **V51) if nm_ == "es5" else ES6(9, origin=4, sig=0.02, eps=EPS, **V51)
        for k, x in enumerate(tr0):
            w = (1.0, 0.2) if (k // 40) % 2 else (1.0, 1.0)
            r = c.setting(w); sink.append(r); c.observe(w, x[0] + 0.01 * (r - 4) * (k % 3), x[1] - 0.005 * abs(r - 4))
    print(f"# ES6(jt end, alt off) == ES5 on a trace with weight changes: {s1 == s2}")
    for f_ in ("stream", "pmoe"): print(f"# ladders {f_}: " + "; ".join(f"{s_} {ladder(s_, ('971569', 0, 's8x4', f_))}" for s_ in SCH if s_ != "v51L"))
    RES = defaultdict(list)
    for key in sorted(CONT):
        jid, rep, v, fam = key
        trs = CONT[key] if not a.long else [CONT[key][0] + CONT[key][1] + CONT[key][0] + CONT[key][1]]
        for sch in SCH:
            for wk in WK:
                xs = [run(sch, key, tr, wk) for tr in trs]
                g = st.mean(x[0] for x in xs); nf = NF.get((jid, rep, v, fam, wk), NF.get((jid, rep, v, fam, "eq"), 0.0))
                RES[(sch, v, fam, wk)].append(dict(jid=jid, gain=g, nf=nf, og=xs[0][1], conv=[x[2] for x in xs], alts=sum(x[3] for x in xs), ok=g >= -max(nf, EPS)))
    for wk in WK:
        print(f"\n== {wk}: gain (mean of 4 truths) r=retention vs oracle-all f=lower-bound fails c=median convergence windows")
        print("| pair | oracle | " + " | ".join(SCH) + " |"); print("|--|--|" + "--|" * len(SCH))
        for v, fam in PAIRS:
            oa = st.mean(x["og"] for x in RES[("b", v, fam, wk)]); cells = []
            for sch in SCH:
                xs = RES[(sch, v, fam, wk)]; g = st.mean(x["gain"] for x in xs)
                cv = [c for x in xs for c in x["conv"]]
                cvs = "" if wk == "fb" else (" c" + (f"{st.median([c for c in cv if c]):.0f}" if any(cv) else "never") + (f"({sum(1 for c in cv if not c)}n)" if None in cv and any(cv) else ""))
                cells.append(f"{g * 100:+.1f}% r{(g / oa if oa > 0.005 else float('nan')):.2f} f{sum(1 for x in xs if not x['ok'])}{cvs}")
            print(f"| {v}｜{fam} | {oa * 100:+.1f}% | " + " | ".join(cells) + " |")
    print("\n== totals: fails / cells; median retention (oracle > 0.5 %) over eq, Dhi, fb and per weight; alt probes")
    for sch in SCH:
        line = []
        for wsel in (WK, ["eq"], ["Dhi"], ["fb"]):
            rr = [x["gain"] / x["og"] for k, l in RES.items() if k[0] == sch and k[3] in wsel for x in l if x["og"] > 0.005]
            line.append(f"{st.median(rr):.2f}")
        xs = [x for k, l in RES.items() if k[0] == sch for x in l]
        print(f"   {sch:5s}: fails {sum(1 for x in xs if not x['ok'])}/{len(xs)}  retention all {line[0]} eq {line[1]} Dhi {line[2]} fb {line[3]}  alt probes {sum(x['alts'] for x in xs)}"
              + "".join(f"\n          FAIL {k[1]}|{k[2]} {k[3]} ({x['jid']}) gain {x['gain'] * 100:+.2f}% nf {x['nf'] * 100:.2f}%" for k, l in RES.items() if k[0] == sch for x in l if not x["ok"]))
    print("\n== replay vs GPU for b on 971669 (mean of 2 reps): replay | GPU")
    for wk in WK:
        print(f"   {wk}: " + "  ".join(f"{v}|{fam} {st.mean(x['gain'] for x in RES[('b', v, fam, wk)] if x['jid'] == '971669') * 100:+.1f}|{st.mean(GPU[(v, fam, wk)]) * 100:+.1f}" for v, fam in PAIRS if GPU.get((v, fam, wk))))
if __name__ == "__main__":
    main()
