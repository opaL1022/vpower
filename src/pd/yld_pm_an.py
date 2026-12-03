"""yld_pm_an.py -- analysis for yld_pm.py (pre-registration: pd/MEASURE.md "只切流量（續）：真實 fused_moe 施壓者用 SM 數間接限流").
usage: python yld_pm_an.py DIR   (reads DIR/ypm.jsonl and, if present, DIR/ncu_pm.csv + DIR/ncu_ncall)
Ratios are divided only by the same rep's alone arm. Pressurer GB/s = bytes per call / in-arm, in-burst time per call.
pmoe byte models: W (expert weights, 603,979,776 B) and NCU (measured DRAM read+write per call). Stream loads: exact (1 GiB / call).
Verdict 1 (primary victim s8x4): does the total (victim on GB/s + pressurer in-arm GB/s) rise when pmoe gets fewer SMs?
Verdict 2: do the pmoe points lie on the same victim-ratio-vs-pressurer-GB/s curve as the in-job stream points (+-0.05)?"""
import csv, json, os, statistics as st, sys
from collections import defaultdict
D = sys.argv[1]
R = [json.loads(l) for l in open(f"{D}/ypm.jsonl")]
arms = [r for r in R if r.get("kind") == "arm"]
cal = next((r for r in R if r.get("kind") == "loadcal"), {})
meta = cal.get("loads", {}); W = cal.get("w_bytes", 603979776)
for k in ("partition", "gate", "gate2"):
    x = next((r for r in R if r.get("kind") == k), None)
    if x: print(f"{k}: " + json.dumps({a: b for a, b in x.items() if a != "kind"}))
# ---- ncu byte model
NCU = None
try:
    ncall = int(open(f"{D}/ncu_ncall").read().strip()) if os.path.exists(f"{D}/ncu_ncall") else 2
    rows = list(csv.reader(open(f"{D}/ncu_pm.csv")))
    hi = next(i for i, r in enumerate(rows) if "dram__bytes_read.sum" in r)
    hdr = rows[hi]; units = rows[hi + 1]; data = rows[hi + 2:]
    ir, iw, it = hdr.index("dram__bytes_read.sum"), hdr.index("dram__bytes_write.sum"), hdr.index("gpu__time_duration.sum")
    sc = {"byte": 1, "Kbyte": 1e3, "Mbyte": 1e6, "Gbyte": 1e9, "KB": 1e3, "MB": 1e6, "GB": 1e9}
    tsc = {"nsecond": 1e-3, "usecond": 1, "msecond": 1e3, "ns": 1e-3, "us": 1, "ms": 1e3}
    rd = wr = tt = 0.0; nk = 0
    for r in data:
        if len(r) <= max(ir, iw, it): continue
        try:
            rd += float(r[ir].replace(",", "")) * sc.get(units[ir], 1); wr += float(r[iw].replace(",", "")) * sc.get(units[iw], 1)
            tt += float(r[it].replace(",", "")) * tsc.get(units[it], 1e-3); nk += 1
        except ValueError: pass
    if nk:
        NCU = (rd + wr) / ncall
        print(f"ncu: {nk} kernels over {ncall} calls; per call DRAM read {rd / ncall / 1e6:,.0f} MB + write {wr / ncall / 1e6:,.0f} MB "
              f"= {NCU / 1e6:,.0f} MB (W = {W / 1e6:,.0f} MB, alpha = {NCU / W:.3f}); kernel time {tt / ncall:,.0f} us/call (ncu, serialized)")
except Exception as ex:
    print(f"ncu byte model unavailable ({ex!r}); NCU model = W")
if NCU is None: NCU = W
A = defaultdict(dict)
for r in arms: A[(r["victim"], r["load"])][r["rep"]] = r
PML = sorted([l for l in {k[1] for k in A} if l.startswith("pm")], key=lambda x: -int(x[2:]))
STL = [l for l in ["inf", "c1800", "c1100", "c0500"] if any(k[1] == l for k in A)]
LOADS = PML + STL
VICS = [v for v in ["s8x4", "v6_128", "moe_128"] if (v, "none") in A]
REPS = sorted({r["rep"] for r in arms if r["rep"] >= 0})
def md(x):
    x = [v for v in x if v is not None]; return st.median(x) if x else None
def rng(x):
    x = [v for v in x if v is not None]; return (max(x) - min(x)) if len(x) > 1 else 0.0
def f(x, p=3): return "—" if x is None else f"{x:.{p}f}"
def i0(x): return "—" if x is None else f"{x:,.0f}"
def bytes_of(l, model): return (W if model == "W" else NCU) if l.startswith("pm") else (1 << 30)
def ratio_t(v, l, rep):
    a, b = A[(v, "none")].get(rep), A[(v, l)].get(rep)
    if not a or not b or b.get("us_on") is None: return None
    return b["us_on"] / a["us_all"]
def spin_r(l, rep): return ratio_t("spin", l, rep)
def pgbs(v, l, rep, model):
    b = A[(v, l)].get(rep)
    if not b or not b.get("pre_call_us"): return None
    return bytes_of(l, model) / (b["pre_call_us"] * 1e-6) / 1e9
def pcall(v, l): return md([(A[(v, l)].get(r) or {}).get("pre_call_us") for r in REPS])

print("\n== pressurer alone (victim none): eager us/call, in-burst us/call (median of reps), time x vs pm92 / inf, GB/s W | NCU")
for l in LOADS:
    m = meta.get(l, {}); pc = pcall("none", l); base = pcall("none", "pm92" if l.startswith("pm") else "inf")
    gw = md([pgbs("none", l, r, "W") for r in REPS]); gn = md([pgbs("none", l, r, "N") for r in REPS])
    print(f"  {l:6s} SMs {m.get('sms', 92)}  eager {m.get('alone_eager_us', '—')} us  in-burst {f(pc, 1)} us (spread {f(rng([(A[('none', l)].get(r) or {}).get('pre_call_us') for r in REPS]), 1)})"
          f"  x{f(pc / base if pc and base else None, 2)}  GB/s {i0(gw)}" + (f" | NCU {i0(gn)}" if l.startswith("pm") else "")
          + (f"  target {m.get('target')}" if "target" in m else ""))
print("\n== clock per load: spin on/alone, clk MHz_on, nvidia-smi min MHz over all arms of the load, any 0x4, mean power W")
CLK = {}
for l in ["none"] + LOADS:
    clk = md([(A[("clk", l)].get(r) or {}).get("MHz_on" if l != "none" else "MHz_all") for r in REPS]); CLK[l] = clk
    rs = [x for (v, ll), d_ in A.items() if ll == l for x in d_.values()]
    mn = min([x["smi_MHz_min"] for x in rs if x.get("smi_MHz_min") is not None], default=None)
    pw = md([x.get("power_W") for x in rs])
    sr = md([spin_r(l, r) for r in REPS]) if l != "none" else 1.0
    print(f"  {l:6s} spin {f(sr)}  clk {f(clk, 0)} MHz  smi_min {f(mn, 0)}  0x4 {any(x.get('cap') for x in rs)}  power {f(pw, 0)} W")

TAB = {}
for v in VICS:
    alone = md([(A[(v, "none")].get(r) or {}).get("GBs_all") for r in REPS])
    print(f"\n== victim {v}: alone {i0(alone)} GB/s (spread {i0(rng([(A[(v, 'none')].get(r) or {}).get('GBs_all') for r in REPS]))})")
    print(f"  {'load':6s} {'on/alone raw (÷spin) [spread]':>32s} {'V on':>7s} {'P in-arm W':>10s} {'P NCU':>7s} {'tot W':>7s} {'tot NCU':>8s} {'n_on':>5s}")
    for l in LOADS:
        rr = [ratio_t(v, l, r) for r in REPS]
        g = [1 / x if x else None for x in rr]
        gs = [(1 / x) * (spin_r(l, r) or 1) if x else None for r, x in zip(REPS, rr)]
        von = [(A[(v, l)].get(r) or {}).get("GBs_on") for r in REPS]
        vons = [x * (spin_r(l, r) or 1) if x is not None else None for r, x in zip(REPS, von)]
        d_ = dict(g=md(g), gs=md(gs), g_rng=rng(g), von=md(von))
        for mdl in ("W", "N"):
            pin = [pgbs(v, l, r, mdl) for r in REPS]
            tot = [a_ + b_ if a_ is not None and b_ is not None else None for a_, b_ in zip(von, pin)]
            tots = [a_ + b_ if a_ is not None and b_ is not None else None for a_, b_ in zip(vons, pin)]
            d_[f"pin{mdl}"] = md(pin); d_[f"pin{mdl}_rep"] = dict(zip(REPS, pin))
            d_[f"tot{mdl}"] = md(tot); d_[f"tot{mdl}_rep"] = dict(zip(REPS, tot)); d_[f"tots{mdl}_rep"] = dict(zip(REPS, tots))
        d_["von_rep"] = dict(zip(REPS, von))
        TAB[(v, l)] = d_
        non = md([(A[(v, l)].get(r) or {}).get("n_on") for r in REPS])
        print(f"  {l:6s} {f(d_['g']):>14s} ({f(d_['gs'])}) [{f(d_['g_rng'])}] {i0(d_['von']):>7s} {i0(d_['pinW']):>10s} "
              f"{i0(d_['pinN']) if l.startswith('pm') else '':>7s} {i0(d_['totW']):>7s} {i0(d_['totN']) if l.startswith('pm') else '':>8s} {i0(non):>5s}")

def verdict(v, mdl, clockcorr):
    key = f"tots{mdl}_rep" if clockcorr else f"tot{mdl}_rep"
    t92 = TAB[(v, "pm92")][key]; better, worse, flat, elig, lines = [], [], [], [], []
    for l in PML[1:]:
        t = TAB.get((v, l))
        if not t or t["g"] is None: continue
        per = [t[key][r] / t92[r] for r in REPS if t[key].get(r) and t92.get(r)]
        if not per: continue
        tr = md(per)
        if t["g"] < 0.97:
            elig.append(l)
            if tr >= 1.03 and min(per) > 1.0: better.append(l); tag = "BETTER"
            elif tr <= 0.97 and max(per) < 1.0: worse.append(l); tag = "WORSE"
            else: flat.append(l); tag = "flat"
        else: tag = "victim saturated: not judged"
        lines.append(f"{l}: {tr:.3f} {[round(x, 3) for x in per]} {tag}")
    if better: vd = "BETTER"
    elif worse and not flat: vd = "WORSE"
    elif elig: vd = "FLAT"
    else: vd = "NONE"
    return vd, lines
print("\n== verdict 1 (pre-registered): total(pmK) / total(pm92) per rep; primary s8x4; byte model W and NCU; raw and victim ÷spin")
VD = {}
for v in VICS:
    if (v, "pm92") not in TAB: continue
    for mdl in ("W", "N"):
        for cc in (False, True):
            vd, lines = verdict(v, mdl, cc); VD[(v, mdl, cc)] = vd
            print(f"  {v:8s} {('NCU' if mdl == 'N' else 'W'):3s} {'÷spin' if cc else 'raw  '}: {vd:6s} | " + "; ".join(lines))
if ("s8x4", "W", False) in VD:
    vs = {VD[("s8x4", m, c)] for m in ("W", "N") for c in (False, True)}
    if len(vs) == 1:
        x = vs.pop(); txt = {"BETTER": "優於純重新分配（限流拿回浪費）", "WORSE": "比純重新分配差", "FLAT": "只是重新分配", "NONE": "無判定（受害者都已回滿）"}[x]
    else:
        raw = {VD[("s8x4", m, False)] for m in ("W", "N")}
        txt = ("依位元組模型而定，無判定 " if len(raw) > 1 else "時脈校正前後不一致，無判定 ") + str({f"{m}/{'÷spin' if c else 'raw'}": VD[('s8x4', m, c)] for m in ('W', 'N') for c in (False, True)})
    print(f"  VERDICT 1 (s8x4): {txt}")
print("\n== break-even byte multiplier k (on W) at which total(pmK) == total(pm92), s8x4: k = (V_K - V_92) / (P_92,W - P_K,W); measured alpha = NCU/W = "
      f"{NCU / W:.3f}. total rises with SM limiting iff alpha < k (when V_K > V_92).")
for v in VICS:
    if (v, "pm92") not in TAB: continue
    t92 = TAB[(v, "pm92")]; out = []
    for l in PML[1:]:
        t = TAB.get((v, l))
        if t and None not in (t["von"], t92["von"], t["pinW"], t92["pinW"]) and t92["pinW"] != t["pinW"]:
            out.append(f"{l}: {(t['von'] - t92['von']) / (t92['pinW'] - t['pinW']):.2f}")
    print(f"  {v}: " + ", ".join(out))
print("\n== exchange rate between adjacent SM levels (victim gain / pressurer give-up, in-arm), W | NCU")
for v in VICS:
    ex = []
    for a_, b_ in zip(PML, PML[1:]):
        ta, tb = TAB.get((v, a_)), TAB.get((v, b_))
        if not ta or not tb or None in (ta["von"], tb["von"], ta["pinW"], tb["pinW"]) or ta["pinW"] == tb["pinW"]: continue
        ex.append(f"{a_}->{b_}: {(tb['von'] - ta['von']) / (ta['pinW'] - tb['pinW']):+.2f} | {(tb['von'] - ta['von']) / (ta['pinN'] - tb['pinN']):+.2f}")
    print(f"  {v}: " + ", ".join(ex))
print("\n== verdict 2 (pre-registered): pmoe points vs the in-job stream curve (s8x4 on/alone vs pressurer in-arm GB/s), tolerance 0.05")
for v in VICS:
    pts = sorted([(TAB[(v, l)]["pinW"], TAB[(v, l)]["g"], l) for l in STL if (v, l) in TAB and TAB[(v, l)]["g"] is not None and TAB[(v, l)]["pinW"]])
    if len(pts) < 2: continue
    print(f"  {v} stream curve: " + ", ".join(f"{l} ({x:,.0f} GB/s, {y:.3f})" for x, y, l in pts))
    for mdl in ("N", "W"):
        res = []
        for l in PML:
            t = TAB.get((v, l)); x = t and t[f"pin{mdl}"]
            if not x or t["g"] is None: continue
            if x < pts[0][0] or x > pts[-1][0]: res.append((l, x, t["g"], None, "outside")); continue
            for (x0, y0, _), (x1, y1, _) in zip(pts, pts[1:]):
                if x0 <= x <= x1:
                    yi = y0 + (y1 - y0) * (x - x0) / (x1 - x0) if x1 > x0 else y0; break
            dd = t["g"] - yi
            res.append((l, x, t["g"], dd, "same" if abs(dd) <= 0.05 else ("below (hurts more per GB/s)" if dd < 0 else "above (hurts less)")))
        ins = [r for r in res if r[3] is not None]
        if not ins: vd = "無判定（pmoe 點都在串流曲線範圍外）"
        elif all(abs(r[3]) <= 0.05 for r in ins): vd = "同一條曲線"
        elif sum(r[3] < -0.05 for r in ins) * 2 >= len(ins) and not any(r[3] > 0.05 for r in ins): vd = "pmoe 每 GB/s 傷害較大"
        elif sum(r[3] > 0.05 for r in ins) * 2 >= len(ins) and not any(r[3] < -0.05 for r in ins): vd = "pmoe 每 GB/s 傷害較小"
        else: vd = "混合"
        print(f"   {('NCU' if mdl == 'N' else 'W'):3s}: " + "; ".join(f"{l} x={x:,.0f} y={y:.3f} d={f(dd)} {tag}" for l, x, y, dd, tag in res) + f"  -> {vd}"
              + ("  (PRIMARY: s8x4, NCU)" if v == "s8x4" and mdl == "N" else ""))
