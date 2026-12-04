"""yld_bwa2_an.py -- analysis for yld_bwa2.py (BWA G1b; pre-registration pd/MEASURE.md "BWA G1b").
usage: python yld_bwa2_an.py DIR   (reads DIR/ybw.jsonl, writes DIR/jcurves.json for the controller replay)
Equal-value objective J = T_victim + T_load: T_victim = victim alone time / on time (same rep), T_load = load in-arm GB/s / the family's
unpaced load alone GB/s (stream family: inf; pmoe family: pmoe). pmoe GB/s uses the NCU byte model (alpha 1.554, 962527)."""
import json, math, statistics as st, sys
from collections import defaultdict
D = sys.argv[1]
R = [json.loads(l) for l in open(f"{D}/ybw.jsonl")]
ALPHA = 1.554
arms = [r for r in R if r.get("kind") == "arm" and r.get("rep", -1) >= 0]
meta = next((r for r in R if r.get("kind") == "loadcal"), {}).get("loads", {})
for k in ("partition", "gate"):
    x = next((r for r in R if r.get("kind") == k), None)
    if x: print(f"{k}: " + json.dumps({a: b for a, b in x.items() if a not in ("kind", "ref_dec")}))
A = defaultdict(dict)
for r in arms: A[(r["victim"], r["load"])][r["rep"]] = r
REPS = sorted({r["rep"] for r in arms})
def md(x):
    x = [v for v in x if v is not None]; return st.median(x) if x else None
def f(x, p=3): return "—" if x is None else f"{x:.{p}f}"
def i0(x): return "—" if x is None else f"{x:,.0f}"
def ratio(v, l, rep):
    a_, b_ = A[(v, "none")].get(rep), A[(v, l)].get(rep)
    if not a_ or not b_ or b_.get("us_on") is None or not a_.get("us_all"): return None
    return a_["us_all"] / b_["us_on"]
def lgbs(v, l, rep):
    b_ = A[(v, l)].get(rep)
    if not b_ or not b_.get("load_GBs_in_arm"): return None
    return b_["load_GBs_in_arm"] * (ALPHA if l.startswith("pm") else 1.0)
def alone(l): return md([lgbs("none", l, r) for r in REPS])
def smi(v, l): return md([(A[(v, l)].get(r) or {}).get("smi_MHz") for r in REPS])
def cap4(v, l): return any((A[(v, l)].get(r) or {}).get("cap") for r in REPS)

STREAM = ["inf", "c4000", "c3500", "c3000", "c2500", "c2000", "c1500"]
CTRL = ["z3000", "z2000", "hinf", "h3000"]
PMOE = ["pmoe", "pm85", "pm70", "pm55", "pm40"]
VIC = [v for v in ("s8x4", "v6_128", "moe_128") if (v, "none") in A]
def base(l): return "pmoe" if l.startswith("pm") else "inf"

print("\n== loads alone (load-only arms, median of reps; pm* in NCU GB/s); smi MHz; 0x4 seen")
for l in STREAM + CTRL + PMOE + ["g1800", "gb1800", "c1800"]:
    if ("none", l) in A: print(f"  {l:7s} {i0(alone(l))} GB/s  smi {i0(smi('none', l))}  0x4 {cap4('none', l)}  meta {json.dumps({k: v for k, v in meta.get(l, {}).items() if k in ('target', 'nominal', 'achieved', 'gap_us', 'blocks', 'frac')})}")

J = {}
def jrep(v, l, r):
    y = ratio(v, l, r); x = lgbs(v, l, r); a = lgbs("none", base(l), r)
    return (y + x / a) if (y and x and a) else None
print("\n== equal-value J = T_victim + T_load per rep; gain vs the unpaced arm of the same family (inf / pmoe), median [min, max]")
OUTJ = {}
for v in VIC:
    print(f"-- {v}")
    for l in STREAM + CTRL + PMOE:
        if (v, l) not in A: continue
        js = [jrep(v, l, r) for r in REPS]; jb = [jrep(v, base(l), r) for r in REPS]
        g = [(a / b - 1) for a, b in zip(js, jb) if a and b]
        J[(v, l)] = dict(J=md(js), g=md(g), gmin=min(g) if g else None, gmax=max(g) if g else None, Tv=md([ratio(v, l, r) for r in REPS]),
                         x=md([lgbs(v, l, r) for r in REPS]), smi=smi(v, l))
        t = J[(v, l)]
        print(f"   {l:7s} J {f(t['J'])}  gain {f(t['g'] * 100 if t['g'] is not None else None, 1)}% [{f(t['gmin'] * 100 if t['gmin'] is not None else None, 1)}, "
              f"{f(t['gmax'] * 100 if t['gmax'] is not None else None, 1)}]  T_v {f(t['Tv'])}  load in-arm {i0(t['x'])}  smi {i0(t['smi'])}  0x4 {cap4(v, l)}")
        OUTJ[f"{v}|{l}"] = dict(J=t["J"], gain=t["g"], Tv=t["Tv"], load_GBs=t["x"], load_alone=alone(l), base_alone=alone(base(l)))

print("\n== verdicts (pre-registered)")
def gainv(v, fam):
    out = []
    for l in fam:
        t = J.get((v, l))
        if t and t["g"] is not None: out.append((l, t))
    return out
for v in VIC:
    for fam, nm in ((STREAM, "stream"), (PMOE, "pmoe")):
        g = gainv(v, fam)
        if not g: continue
        best = max(g, key=lambda x: x[1]["g"])
        sig = best[0] not in ("inf", "pmoe") and best[1]["gmin"] > 0.01
        seq = [t["g"] for _, t in g]; peaks = 0
        for i in range(len(seq)):
            l_ = seq[i - 1] if i > 0 else -9; r_ = seq[i + 1] if i + 1 < len(seq) else -9
            if seq[i] > l_ + 0.005 and seq[i] > r_ + 0.005: peaks += 1
        bad = [l for l, _ in g if l.startswith("c") and abs((meta.get(l, {}).get("achieved") or 0) / (meta.get(l, {}).get("target") or 1) - 1) > 0.15]
        if bad: print(f"   ** calibration > 15% off for {bad}: STOP condition **")
        print(f"   {v:8s}| {nm:6s}: best {best[0]} gain {best[1]['g'] * 100:+.1f}% (min rep {best[1]['gmin'] * 100:+.1f}%) -> "
              f"{'收益（3 rep 皆 > +1%）' if sig else '無可分辨收益'}; local maxima (> 0.5% above both neighbours) {peaks} -> {'單峰' if peaks <= 1 else '非單峰'}")
def diff(v, a_, b_):
    da = [jrep(v, a_, r) for r in REPS]; db = [jrep(v, b_, r) for r in REPS]
    d = [x - y for x, y in zip(da, db) if x and y]
    return d
print("   mechanism: (a) smooth vs bursty at the same average rate: J(c) - J(z); (b) CTAs: J(h) - J(full) at the same pacing")
for v in VIC:
    for a_, b_, lab in (("c3000", "z3000", "a 3000"), ("c2000", "z2000", "a 2000"), ("hinf", "inf", "b inf"), ("h3000", "c3000", "b 3000")):
        d = diff(v, a_, b_)
        if not d: continue
        same = all(x > 0 for x in d) or all(x < 0 for x in d)
        verdict = ("有作用" if (abs(md(d)) > 0.02 and same) else ("無作用" if abs(md(d)) <= 0.01 else "無判定"))
        print(f"   {v:8s} ({lab}) J({a_}) - J({b_}) median {md(d):+.3f} reps [{', '.join(f'{x:+.3f}' for x in d)}] -> {verdict}")
    s0, s1 = smi(v, "inf"), smi(v, "c3000")
    if s0 and s1: print(f"   {v:8s} (c clock) smi inf {s0:.0f} vs c3000 {s1:.0f} MHz ({(s1 / s0 - 1) * 100:+.1f}%) -> {'時脈有作用' if abs(s1 / s0 - 1) > 0.02 else '時脈無作用'}")
print("   spin victim (compute only; on/alone = issue-slot sharing, no memory):")
for l in ["inf", "c3000", "z3000", "hinf", "h3000"]:
    print(f"     {l:6s} {f(md([ratio('spin', l, r) for r in REPS]))}")

print("\n== gated limiters (s8x4): on/alone and load in-arm; extra time per call over alone")
for l in ["c1800", "g1800", "gb1800", "inf"]:
    y = md([ratio("s8x4", l, r) for r in REPS])
    print(f"   {l:7s} on/alone {f(y)}  1/T-1 {f(1 / y - 1 if y else None)}  load in-arm {i0(md([lgbs('s8x4', l, r) for r in REPS]))}")

print("\n== (P1) origin overhead, alone (per-round paired ratio vs plain; CI half-width 1.96 x 1.4826 x MAD / sqrt(n))")
ov = [r for r in R if r.get("kind") == "overhead"]
if ov:
    names = list(ov[0]["us_per_call"].keys()); allr = {n: [] for n in names}
    for r in ov:
        for n in names: allr[n] += r["us_per_call"][n]
    print("   us/call median: " + ", ".join(f"{n} {st.median(allr[n]):.1f}" for n in names) + f"  (n {len(allr['plain'])})")
    for n in names:
        if n == "plain": continue
        rr = [x / y - 1 for x, y in zip(allr[n], allr["plain"])]; m = st.median(rr)
        mad = st.median([abs(x - m) for x in rr]); hw = 1.96 * 1.4826 * mad / math.sqrt(len(rr))
        if hw > 0.0025: vv = "無法分辨（CI 半寬 > 0.25%）"
        elif m + hw <= 0.005: vv = "過（≤ 0.5%）"
        elif m - hw > 0.005: vv = "不過（> 0.5%）"
        else: vv = "邊界"
        print(f"   {n:5s} vs plain: median {m * 100:+.3f}%  (CI half-width {hw * 100:.3f}%) -> {vv}{'  ** > 5%: STOP condition **' if m > 0.05 else ''}")
la = [r for r in R if r.get("kind") == "latency"]
if la:
    print("\n== k_rlb (poll 8) flag reaction at cap 1800, pooled p99 over reps (q = %.0f ns)" % la[0]["q_ns"])
    for k_ in ("set", "clear"):
        print(f"   {k_}: p50 {md([r[k_]['p50'] for r in la])}  p99 {md([r[k_]['p99'] for r in la])}  max {max(r[k_]['max'] or 0 for r in la)}  neg {sum(r[k_]['neg'] for r in la)}  n {sum(r[k_]['n'] for r in la)}")
json.dump(OUTJ, open(f"{D}/jcurves.json", "w"), indent=1)
