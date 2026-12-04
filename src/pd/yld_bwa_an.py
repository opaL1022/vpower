"""yld_bwa_an.py -- analysis for yld_bwa.py (BWA G1; pre-registration: pd/MEASURE.md "BWA G1：整卡共用組態下的響應曲線、
token bucket 開銷與重疊旗標"). usage: python yld_bwa_an.py DIR   (reads DIR/ybw.jsonl)
Ratios are divided only by the same rep's alone arm (3-rep medians reported, per-rep values for verdicts).
pmoe GB/s uses the NCU byte model measured in 962527 (alpha = NCU/W = 1.554, cross-job constant)."""
import json, math, statistics as st, sys
from collections import defaultdict
D = sys.argv[1]
R = [json.loads(l) for l in open(f"{D}/ybw.jsonl")]
ALPHA = 1.554; W = 603979776
arms = [r for r in R if r.get("kind") == "arm" and r.get("rep", -1) >= 0]
cal = next((r for r in R if r.get("kind") == "loadcal"), {}); meta = cal.get("loads", {})
for k in ("partition", "gate"):
    x = next((r for r in R if r.get("kind") == k), None)
    if x: print(f"{k}: " + json.dumps({a: b for a, b in x.items() if a != "kind"}))
A = defaultdict(dict)
for r in arms: A[(r["victim"], r["load"])][r["rep"]] = r
REPS = sorted({r["rep"] for r in arms})
def md(x):
    x = [v for v in x if v is not None]; return st.median(x) if x else None
def rg(x):
    x = [v for v in x if v is not None]; return (max(x) - min(x)) if len(x) > 1 else 0.0
def f(x, p=3): return "—" if x is None else f"{x:.{p}f}"
def i0(x): return "—" if x is None else f"{x:,.0f}"
def ratio(v, l, rep, base=None):
    """victim on/alone progress ratio (alone time / on time) for one rep."""
    a_, b_ = A[(base or v, "none")].get(rep), A[(v, l)].get(rep)
    if not a_ or not b_ or b_.get("us_on") is None or not a_.get("us_all"): return None
    return a_["us_all"] / b_["us_on"]
def lgbs(v, l, rep):
    b_ = A[(v, l)].get(rep)
    if not b_ or not b_.get("pre_call_us"): return None
    nb = ALPHA * W if l == "pmoe" else meta.get(l, {}).get("bytes_model", 1 << 30)
    return nb / (b_["pre_call_us"] * 1e-6) / 1e9
def palone(l): return md([lgbs("none", l, r) for r in REPS])
def clkmhz(v, l): return md([(A[(v, l)].get(r) or {}).get("MHz_on" if l != "none" else "MHz_all") for r in REPS])
def cap0x4(l): return any(x.get("cap") for (v, ll), d in A.items() if ll == l for x in d.values())
def smimin(l): return min([x["smi_MHz_min"] for (v, ll), d in A.items() if ll == l for x in d.values() if x.get("smi_MHz_min")], default=None)

LA = [l for l in ["inf", "c3000", "c2400", "c1800", "c1100", "c0500", "pmoe"] if any(k[1] == l for k in A)]
LG = [l for l in ["g1800", "g0500"] if any(k[1] == l for k in A)]
LD = [l for l in ["dinf", "d1800", "d1100", "d0800", "d0500"] if any(k[1] == l for k in A)]
print("\n== loads alone (in-burst GB/s, median of reps; pmoe = NCU bytes alpha 1.554); clk MHz with clk victim; 0x4 anywhere in that load's arms; smi min MHz")
for l in LA + LG + LD + ["rinf", "rc1800"]:
    m = meta.get(l, {})
    vc = "clk" if not l.startswith("d") else "clk@pre"
    print(f"  {l:7s} alone {i0(palone(l))} GB/s  target {m.get('target', '—')}  clk_on {f(clkmhz(vc, l), 0)}  0x4 {cap0x4(l)}  smi_min {f(smimin(l), 0)}")
print(f"  clk alone {f(clkmhz('clk', 'none'), 0)} MHz (dec stream), {f(clkmhz('clk@pre', 'none'), 0)} MHz (pre stream)")

# ---- (a) forward curves, whole card
print("\n== (a) whole-card: victim on S_DEC (high prio) vs prefill-side load on S_PRE; on/alone raw (÷spin) [spread]; load in-arm GB/s; total")
TAB = {}
for v in ["s8x4", "v6_128", "moe_128", "spin"]:
    if (v, "none") not in A: continue
    va = md([(A[(v, "none")].get(r) or {}).get("GBs_all") for r in REPS])
    print(f"-- {v}: alone {i0(va)} GB/s")
    for l in LA + LG:
        if (v, l) not in A: continue
        rr = [ratio(v, l, r) for r in REPS]; sp_ = [ratio("spin", l, r) for r in REPS]
        y = md(rr); ys = md([x / s if x and s else None for x, s in zip(rr, sp_)])
        x = md([lgbs(v, l, r) for r in REPS]); tot = (y * va + x) if (y and va and x) else None
        TAB[(v, l)] = dict(y=y, x=x, va=va, reps=rr, xr=[lgbs(v, l, r) for r in REPS])
        print(f"   {l:7s} {f(y)} ({f(ys)}) [{f(rg(rr))}]  load in-arm {i0(x)}  total {i0(tot)}  n_on {md([(A[(v, l)].get(r) or {}).get('n_on') for r in REPS])}")
print("\n-- exchange rate (victim GB/s gained / load in-arm GB/s given up), adjacent stream caps, whole card")
for v in ["s8x4", "v6_128", "moe_128"]:
    seq = [l for l in ["inf", "c3000", "c2400", "c1800", "c1100", "c0500"] if (v, l) in TAB]
    out = []
    for a_, b_ in zip(seq, seq[1:]):
        ta, tb = TAB[(v, a_)], TAB[(v, b_)]
        if None in (ta["y"], tb["y"], ta["x"], tb["x"]) or ta["x"] == tb["x"]: continue
        out.append(f"{a_}->{b_} {((tb['y'] - ta['y']) * ta['va']) / (ta['x'] - tb['x']):+.2f}")
    print(f"   {v}: " + ", ".join(out))
print("\n-- log-utility check (report only; BWA G0 finding 1): ln(on/alone) + ln(load in-arm / load alone of inf), vs inf")
pin = palone("inf")
for v in ["s8x4", "v6_128", "moe_128"]:
    if (v, "inf") not in TAB: continue
    base = math.log(TAB[(v, "inf")]["y"]) + math.log(TAB[(v, "inf")]["x"] / pin)
    out = []
    for l in ["c3000", "c2400", "c1800", "c1100"]:
        t = TAB.get((v, l))
        if t and t["y"] and t["x"]: out.append(f"{l} {math.log(t['y']) + math.log(t['x'] / pin) - base:+.3f}")
    print(f"   {v}: " + ", ".join(out))

# ---- partition reference vs whole card (pre-registered verdict A)
print("\n== verdict A (pre-registered): does the whole-card response differ from the same-job partition reference? (s8x4, inf -> c1800)")
pr = {}
for rep in REPS:
    yp_inf, yp_c = ratio("s8x4@ref", "rinf", rep), ratio("s8x4@ref", "rc1800", rep)
    xp_inf, xp_c = lgbs("s8x4@ref", "rinf", rep), lgbs("s8x4@ref", "rc1800", rep)
    yw_inf, yw_c = ratio("s8x4", "inf", rep), ratio("s8x4", "c1800", rep)
    xw_inf, xw_c = lgbs("s8x4", "inf", rep), lgbs("s8x4", "c1800", rep)
    va_p = (A[("s8x4@ref", "none")].get(rep) or {}).get("GBs_all"); va_w = (A[("s8x4", "none")].get(rep) or {}).get("GBs_all")
    if None in (yp_inf, yp_c, xp_inf, xp_c, yw_inf, yw_c, xw_inf, xw_c, va_p, va_w): continue
    eta_p = (yp_c - yp_inf) * va_p / (xp_inf - xp_c); eta_w = (yw_c - yw_inf) * va_w / (xw_inf - xw_c)
    pr[rep] = dict(dy=yw_c - yp_c, deta=eta_w - eta_p, yp_inf=yp_inf, yp_c=yp_c, yw_inf=yw_inf, yw_c=yw_c, eta_p=eta_p, eta_w=eta_w,
                   va_p=va_p, va_w=va_w, xp_inf=xp_inf, xw_inf=xw_inf)
for rep, d in pr.items():
    print(f"   rep {rep}: alone part {d['va_p']:,.0f} / whole {d['va_w']:,.0f} GB/s; |inf part {d['yp_inf']:.3f} (load {d['xp_inf']:,.0f}) whole {d['yw_inf']:.3f} "
          f"(load {d['xw_inf']:,.0f}); |c1800 part {d['yp_c']:.3f} whole {d['yw_c']:.3f}; eta part {d['eta_p']:.2f} whole {d['eta_w']:.2f}")
if pr:
    dy = [d["dy"] for d in pr.values()]; de = [d["deta"] for d in pr.values()]
    mdy, mde = md(dy), md(de)
    same_sign = (all(x > 0 for x in dy) or all(x < 0 for x in dy)), (all(x > 0 for x in de) or all(x < 0 for x in de))
    if (abs(mdy) > 0.05 and same_sign[0]) or (abs(mde) > 0.10 and same_sign[1]): vA = "不同（整卡的響應曲線與分區 harness 不同，η 不能直接搬）"
    elif abs(mdy) <= 0.03 and abs(mde) <= 0.05: vA = "相同（在 c1800 這一點，分區 harness 的曲線可以搬）"
    else: vA = "無判定"
    print(f"   median d_y(c1800) {mdy:+.3f}, d_eta {mde:+.3f} -> VERDICT A: {vA}")

# ---- gated (work-conserving) arms
print("\n== gated limiter (flag set by the victim stream around each victim graph): victim on/alone and load in-arm GB/s vs always-capped / inf")
for v in ["s8x4", "clk"]:
    for l in ["inf"] + [x for p_ in LG for x in (p_, "c" + p_[1:])]:
        if (v, l) not in A: continue
        y = md([ratio(v, l, r) for r in REPS]) if v != "clk" else None
        x = md([lgbs(v, l, r) for r in REPS])
        mh = clkmhz(v, l) if v == "clk" else None
        print(f"   {v:5s} | {l:6s} on/alone {f(y)}  load in-arm {i0(x)}" + (f"  clk {f(mh, 0)} MHz" if mh else ""))

# ---- (b) reverse
print("\n== (b) reverse: prefill-type victim on S_PRE vs decode-type load on S_DEC (high prio); progress on/alone [spread]; decode load in-arm GB/s; binding?")
dinf_x = {v: md([lgbs(v, "dinf", r) for r in REPS]) for v in ["pmoe", "pstr", "clk@pre"]}
for v in ["pmoe", "pstr"]:
    if (v, "none") not in A: continue
    va = md([(A[(v, "none")].get(r) or {}).get("us_all") for r in REPS])
    print(f"-- {v}: alone {f(va, 1)} us per graph-call")
    prev = None
    for l in LD:
        if (v, l) not in A: continue
        rr = [ratio(v, l, r) for r in REPS]; y = md(rr); x = md([lgbs(v, l, r) for r in REPS])
        bind = "—" if l == "dinf" else ("binds" if x is not None and dinf_x[v] and x < 0.97 * dinf_x[v] else "NOT binding (>= 0.97 x dinf in-arm)")
        print(f"   {l:6s} {f(y)} [{f(rg(rr))}]  decode load in-arm {i0(x)}  {bind}  clk {f(clkmhz('clk@pre', l), 0)} MHz")
print("-- decode-type loads alone: " + ", ".join(f"{l} {i0(palone(l))}" for l in LD))

# ---- (c) overhead
print("\n== (c) token-bucket overhead at cap = inf, alone (us per call; per-round paired ratio vs plain)")
OV = [r for r in R if r.get("kind") == "overhead"]
if OV:
    pairs = defaultdict(list); absu = defaultdict(list)
    for r in OV:
        u = r["us_per_call"]
        for k in u:
            absu[k] += u[k]
            if k != "plain": pairs[k] += [b / a - 1 for a, b in zip(u["plain"], u[k])]
    print("   us/call median: " + ", ".join(f"{k} {md(v):.1f}" for k, v in absu.items()) + f"  (n rounds {len(absu['plain'])})")
    for k, v in pairs.items():
        m = md(v); s = sorted(v); n = len(s)
        mad = md([abs(x - m) for x in v]); hw = 1.96 * 1.4826 * mad / math.sqrt(n) if n else None
        if hw is not None and hw > 0.0025: vd = "無法分辨（CI 半寬 > 0.25%）"
        elif m + hw <= 0.005: vd = "過（≤ 0.5%）"
        elif m - hw > 0.005: vd = "不過（> 0.5%）"
        else: vd = "邊界（CI 跨 0.5%）"
        stop = "  ** > 5%: STOP condition **" if m > 0.05 else ""
        print(f"   {k:5s} vs plain: median {m * 100:+.3f}%  (95% CI half-width {hw * 100:.3f}%, n {n}) -> {vd}{stop}")

# ---- (d) latency
print("\n== (d) flag reaction: write (setter %globaltimer) -> first observation by a sampled warp (ns), pooled over reps")
LT = [r for r in R if r.get("kind") == "latency"]
for cap in sorted({r["cap"] for r in LT}, reverse=True):
    rs = [r for r in LT if r["cap"] == cap]
    q = rs[0]["q_ns"]
    for kind in ("set", "clear"):
        p99 = md([r[kind]["p99"] for r in rs]); p50 = md([r[kind]["p50"] for r in rs]); mx = max([r[kind]["max"] or 0 for r in rs])
        n = sum(r[kind]["n"] for r in rs); neg = sum(r[kind]["neg"] for r in rs)
        ok = p99 is not None and p99 < q
        print(f"   cap {cap:6.0f} (q {q:,.0f} ns) {kind:5s}: p50 {i0(p50)}  p99 {i0(p99)}  max {i0(mx)}  n {n}  neg {neg}  -> p99 < q: {ok}")
    print(f"      events/rep {[r['nev'] for r in rs]}, median sampled warps observing an event {[r['cover_med'] for r in rs]} of {rs[0]['ns']}")

# ---- single-parameter model check (coordinator / user request 2026-12-04, registered as an addendum before the formal job):
#      T = 1 - beta * B (victim progress vs the OTHER side's delivered GB/s), least squares through the origin; no piecewise fits.
print("\n== single-parameter model: 1 - T = beta * B through the origin (3-rep medians); max |residual|; linear holds if <= 0.05; beta * d")
def fit(pts):
    pts = [(x, z) for x, z in pts if x is not None and z is not None]
    if not pts: return None, None, 0
    sxx = sum(x * x for x, _ in pts); b = sum(x * z for x, z in pts) / sxx
    return b, max(abs(z - b * x) for x, z in pts), len(pts)
dP = palone("inf"); dD = palone("dinf")
for v in ["s8x4", "v6_128", "moe_128"]:
    pts = [(TAB[(v, l)]["x"], 1 - TAB[(v, l)]["y"]) for l in ["inf", "c3000", "c2400", "c1800", "c1100", "c0500"] if (v, l) in TAB and TAB[(v, l)]["y"]]
    b, res, n = fit(pts)
    if b is None: continue
    print(f"   forward {v:8s}| stream : beta {b:.3e}  max|res| {res:.3f} (n {n}) -> {'linear holds' if res <= 0.05 else 'LINEAR DOES NOT HOLD'}  beta*d_P {b * dP:.2f} (d_P {dP:,.0f})")
    t = TAB.get((v, "pmoe"))
    if t and t["y"] and t["x"]:
        bp = (1 - t["y"]) / t["x"]; print(f"   forward {v:8s}| pmoe   : beta {bp:.3e} (one point, NCU bytes)  beta*d_pmoe {bp * palone('pmoe'):.2f}")
for v in ["pmoe", "pstr"]:
    pts = []
    for l in LD:
        if (v, l) in A:
            pts.append((md([lgbs(v, l, r) for r in REPS]), 1 - (md([ratio(v, l, r) for r in REPS]) or 1)))
    b, res, n = fit(pts)
    if b is None: continue
    print(f"   reverse {v:8s}| dec-str: beta {b:.3e}  max|res| {res:.3f} (n {n}) -> {'linear holds' if res <= 0.05 else 'LINEAR DOES NOT HOLD'}  beta*d_D {b * dD:.2f} (d_D {dD:,.0f})")
pts = [(md([lgbs("s8x4@ref", l, r) for r in REPS]), 1 - (md([ratio("s8x4@ref", l, r) for r in REPS]) or 1)) for l in ("rinf", "rc1800") if ("s8x4@ref", l) in A]
b, res, n = fit(pts)
if b is not None:
    print(f"   partition reference s8x4 (rinf, rc1800): beta {b:.3e}  max|res| {res:.3f} (n {n})  beta*d {b * palone('rinf'):.2f}")
print("   per-rep forward fits (stream caps): beta*d_P min..max over reps; on/alone at the smallest B (c0500) — a loss that does not shrink")
print("   with B points to SM-slot sharing (victim grid > the 320 free slots; the load's 736 blocks keep their slots while sleeping) [inferred]")
for v in ["s8x4", "v6_128", "moe_128"]:
    bd = []
    for ri, r in enumerate(REPS):
        pts = [(TAB[(v, l)]["xr"][ri], 1 - TAB[(v, l)]["reps"][ri]) for l in ["inf", "c3000", "c2400", "c1800", "c1100", "c0500"]
               if (v, l) in TAB and TAB[(v, l)]["reps"][ri] and TAB[(v, l)]["xr"][ri]]
        b, _, _ = fit(pts)
        dr = lgbs("none", "inf", r)
        if b is not None and dr: bd.append(b * dr)
    t5 = TAB.get((v, "c0500"))
    print(f"   {v:8s} beta*d_P per rep {', '.join(f'{x:.2f}' for x in bd)}  (min {min(bd):.2f} max {max(bd):.2f})  on/alone at c0500 {f(t5['y']) if t5 else '—'}"
          if bd else f"   {v}: no per-rep fit")
