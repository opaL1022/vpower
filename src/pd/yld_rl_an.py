"""yld_rl_an.py -- analysis for yld_rl.py (pre-registration: pd/MEASURE.md "只切流量、不切記憶體空間：施壓者 HBM 流量限流").
usage: python yld_rl_an.py DIR   (reads DIR/yrl.jsonl)
Ratios are only divided by the same rep's alone arm. Pressurer GB/s = in-arm, in-burst (load_GBs_in_arm); total = victim GBs_on +
pressurer in-arm GB/s. Verdict on s8x4 (primary); v6_128 / moe_128 byte counts are estimates -> their totals are reported only."""
import json, statistics as st, sys
from collections import defaultdict
D = sys.argv[1]
R = [json.loads(l) for l in open(f"{D}/yrl.jsonl")]
arms = [r for r in R if r.get("kind") == "arm"]
meta = next((r["loads"] for r in R if r.get("kind") == "loadcal"), {})
for k in ("partition", "tprobe", "gate"):
    x = next((r for r in R if r.get("kind") == k), None)
    if x: print(f"{k}: " + json.dumps({a: b for a, b in x.items() if a != "kind"}))
A = defaultdict(dict)   # (victim, load) -> rep -> record
for r in arms: A[(r["victim"], r["load"])][r["rep"]] = r
LOADS = [l for l in ["inf", "c99k", "c1800", "c1400", "c1100", "c0800", "c0500", "pstr"] if any(k[1] == l for k in A)]
VICS = [v for v in ["s8x4", "v6_128", "moe_128"] if (v, "none") in A]
REPS = sorted({r["rep"] for r in arms if r["rep"] >= 0})
def md(x):
    x = [v for v in x if v is not None]; return st.median(x) if x else None
def rng(x):
    x = [v for v in x if v is not None]; return (max(x) - min(x)) if len(x) > 1 else 0.0
def f(x, p=3): return "—" if x is None else f"{x:.{p}f}"
def i0(x): return "—" if x is None else f"{x:,.0f}"
def ratio_t(v, l, rep):        # on/alone time ratio (>1 = slower)
    a, b = A[(v, "none")].get(rep), A[(v, l)].get(rep)
    if not a or not b or b.get("us_on") is None: return None
    return b["us_on"] / a["us_all"]
def spin_r(l, rep): return ratio_t("spin", l, rep)
def ploadin(v, l, rep):
    b = A[(v, l)].get(rep); return b.get("load_GBs_in_arm") if b else None
def pal(l): return md([ploadin("none", l, r) for r in REPS])

print("\n== loads (pressurer alone): target, nominal cap, achieved eager alone, alone in-burst (median of reps), q ns/iter/warp")
for l in LOADS:
    m = meta.get(l, {})
    print(f"  {l:6s} target {m.get('target', '—')}, nominal {m.get('nominal', '—')}, first {m.get('first_achieved', '—')}, "
          f"eager {m.get('alone_eager_GBs', '—')}, in-burst alone {i0(pal(l))} (spread {i0(rng([ploadin('none', l, r) for r in REPS]))}), "
          f"q {m.get('q_ns', '—')} {('bu ' + str(m.get('bu'))) if 'bu' in m else ''}")
if pal("inf") and pal("c99k"):
    print(f"  pacing-code overhead (c99k / inf alone): {pal('c99k') / pal('inf'):.3f}")

print("\n== clock / power per load: spin on/alone, clk MHz_on (median of reps), nvidia-smi min MHz over all arms, any 0x4")
for l in ["none"] + LOADS:
    clk = md([(A[("clk", l)].get(r) or {}).get("MHz_on" if l != "none" else "MHz_all") for r in REPS])
    rs = [x for (v, ll), d in A.items() if ll == l for x in d.values()]
    mn = min([x["smi_MHz_min"] for x in rs if x.get("smi_MHz_min") is not None], default=None)
    cap = any(x.get("cap") for x in rs)
    sr = md([spin_r(l, r) for r in REPS]) if l != "none" else 1.0
    print(f"  {l:6s} spin {f(sr)}  clk {f(clk, 0)} MHz  smi_min {f(mn, 0)}  0x4 {cap}")

TAB = {}
for v in VICS:
    nb_alone = md([(A[(v, "none")].get(r) or {}).get("GBs_all") for r in REPS])
    print(f"\n== victim {v}: alone {i0(nb_alone)} GB/s (spread {i0(rng([(A[(v, 'none')].get(r) or {}).get('GBs_all') for r in REPS]))})")
    print(f"  {'load':6s} {'P alone':>8s} {'GB/s on/alone raw (÷spin) [spread]':>36s} {'V on':>7s} {'P in-arm':>9s} {'total':>7s} {'n_on':>5s}")
    for l in LOADS:
        rr = [ratio_t(v, l, r) for r in REPS]
        g = [1 / x if x else None for x in rr]
        gs = [(1 / x) * (spin_r(l, r) or 1) if x else None for r, x in zip(REPS, rr)]
        von = [(A[(v, l)].get(r) or {}).get("GBs_on") for r in REPS]
        pin = [ploadin(v, l, r) for r in REPS]
        tot = [a + b if a is not None and b is not None else None for a, b in zip(von, pin)]
        non = md([(A[(v, l)].get(r) or {}).get("n_on") for r in REPS])
        TAB[(v, l)] = dict(g=md(g), gs=md(gs), g_rep=dict(zip(REPS, g)), von=md(von), pin=md(pin), tot=md(tot), tot_rep=dict(zip(REPS, tot)),
                           pal=pal(l), alone=nb_alone)
        print(f"  {l:6s} {i0(pal(l)):>8s} {f(md(g)):>14s} ({f(md(gs))}) [{f(rng(g))}] {i0(md(von)):>7s} {i0(md(pin)):>9s} {i0(md(tot)):>7s} {i0(non):>5s}")

print("\n== pre-registered verdict (primary victim s8x4; others reported the same way, byte counts estimated for v6/moe)")
CAPL = [l for l in ["c1800", "c1400", "c1100", "c0800", "c0500"] if l in LOADS]
for v in VICS:
    if (v, "inf") not in TAB: continue
    t_inf = TAB[(v, "inf")]
    print(f"-- {v}{'  (PRIMARY)' if v == 's8x4' else '  (estimate)'}: unlimited on/alone {f(t_inf['g'])}, total {i0(t_inf['tot'])} "
          f"(victim {i0(t_inf['von'])} + pressurer {i0(t_inf['pin'])})")
    better, worse, flat, elig = [], [], [], []
    for l in CAPL:
        t = TAB[(v, l)]
        if t["g"] is None or t["tot"] is None: continue
        per = [t["tot_rep"][r] / t_inf["tot_rep"][r] for r in REPS if t["tot_rep"].get(r) and t_inf["tot_rep"].get(r)]
        tr = md(per); el = t["g"] < 0.97
        tag = ""
        if el:
            elig.append(l)
            if tr >= 1.03 and min(per) > 1.0: better.append(l); tag = "BETTER"
            elif tr <= 0.97 and max(per) < 1.0: worse.append(l); tag = "WORSE"
            else: flat.append(l); tag = "flat"
        else: tag = "victim saturated (>= 0.97): not judged"
        print(f"   {l}: on/alone {f(t['g'])}, total {i0(t['tot'])} = {f(tr)} x unlimited (reps {[round(x, 3) for x in per]}) -> {tag}")
    if v == "s8x4":
        if better: vd = f"優於純重新分配（限流讓合計變多）：{better}"
        elif worse and not flat: vd = f"比純重新分配差（限流讓合計變少）：{worse}"
        elif elig: vd = f"只是重新分配（合計在 ±3% 內）{'；但 ' + str(worse) + ' 變少' if worse else ''}"
        else: vd = "無判定（所有上限下受害者都已 ≥ 0.97）"
        print(f"   VERDICT (s8x4): {vd}")
    # exchange rate between adjacent steps: victim gain / pressurer give-up (in-arm GB/s)
    seq = ["inf"] + CAPL
    ex = []
    for a_, b_ in zip(seq, seq[1:]):
        ta, tb = TAB[(v, a_)], TAB[(v, b_)]
        if None in (ta["von"], tb["von"], ta["pin"], tb["pin"]) or ta["pin"] == tb["pin"]: continue
        ex.append(f"{a_}->{b_}: {(tb['von'] - ta['von']) / (ta['pin'] - tb['pin']):+.2f}")
    print("   exchange rate (dV / -dP, in-arm): " + ", ".join(ex))
    # half the loss
    L0 = 1 - t_inf["g"]; hit = None
    for l in CAPL:
        if TAB[(v, l)]["g"] is not None and 1 - TAB[(v, l)]["g"] <= L0 / 2: hit = l; break
    if hit:
        t = TAB[(v, hit)]; pinf = TAB[(v, "inf")]["pal"]
        print(f"   half loss: unlimited loss {L0:.3f}; first cap with loss <= {L0 / 2:.3f} is {hit} (loss {1 - t['g']:.3f}); pressurer alone "
              f"{i0(t['pal'])} vs {i0(pinf)} GB/s -> pressurer time x{pinf / t['pal']:.2f} alone; in-arm {i0(t['pin'])} vs {i0(t_inf['pin'])}")
        k = CAPL.index(hit); prev = "inf" if k == 0 else CAPL[k - 1]; tp_ = TAB[(v, prev)]
        lp, lh = 1 - tp_["g"], 1 - t["g"]
        if lp != lh and tp_["pal"] and t["pal"]:
            w = (lp - L0 / 2) / (lp - lh); pi = tp_["pal"] + w * (t["pal"] - tp_["pal"])
            print(f"   half loss (linear interpolation {prev}..{hit}, inferred): pressurer alone ~{pi:,.0f} GB/s, time x{pinf / pi:.2f}")
    else:
        print(f"   half loss: unlimited loss {L0:.3f}; no measured cap reaches loss <= {L0 / 2:.3f}")
if ("s8x4", "pstr") in TAB and ("s8x4", "c1800") in TAB:
    a_, b_ = TAB[("s8x4", "pstr")], TAB[("s8x4", "c1800")]
    print(f"\n== pstr (lighter kernel) vs c1800 (token bucket), s8x4: on/alone {f(a_['g'])} vs {f(b_['g'])}; P alone {i0(a_['pal'])} vs {i0(b_['pal'])}; "
          f"P in-arm {i0(a_['pin'])} vs {i0(b_['pin'])}; total {i0(a_['tot'])} vs {i0(b_['tot'])}  (911704 s8x4|pstr: 0.86 = 1/1.165 raw, cross-job)")
