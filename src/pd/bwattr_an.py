"""bwattr_an.py -- analysis of bwattr.py (pre-registered criteria: docs/bandwidth-attribution-and-direct-control.md section 3).
usage: python3 bwattr_an.py <OUT dir with ba_main.jsonl and ncu_units.json>
All per-rep quantities are computed inside the rep (decode reference = mean of that rep's D|bs<bs> arms), then the median over reps."""
import json, os, statistics as st, sys, collections
D = sys.argv[1]
rows = [json.loads(l) for l in open(os.path.join(D, "ba_main.jsonl"))]
arms = [r for r in rows if r.get("kind") == "arm"]
units = next(r for r in rows if r.get("kind") == "units")["units"]
manip = [r for r in rows if r.get("kind") == "manip"]
ncu = json.load(open(os.path.join(D, "ncu_units.json")))
reps = sorted({a["rep"] for a in arms})
med = lambda xs: st.median(xs) if xs else None
def f(x, p=3): return "—" if x is None else f"{x:.{p}f}"
# ---- references per rep
ref = {}
for rp in reps:
    for bs in (32, 128):
        R = [a for a in arms if a["rep"] == rp and a["label"] == f"D|bs{bs}" and a.get("dec_n")]
        if R: ref[(rp, bs)] = dict(mean=st.mean(a["dec_mean_us"] for a in R), med=st.mean(a["dec_med_us"] for a in R),
                                    clk=med([a["clk"] for a in R if a.get("clk")]), sd=st.pstdev([a["dec_mean_us"] for a in R]) / st.mean(a["dec_mean_us"] for a in R))
alone = {}
for a in arms:
    if a["bs"] is None and a["label"].endswith("|alone") and a["mode"] == 0 and a["val"] == 0: alone[(a["rep"], a["unit"])] = a
def pre_ref(rp, unit):
    base = unit.split("@")[0] if "@" in unit else unit
    x = alone.get((rp, base)); return x["pre_rate"] if x and x.get("pre_rate") else None
def per(a):
    rp, bs = a["rep"], a["bs"]; o = dict(label=a["label"], rep=rp, unit=a["unit"], bs=bs, clk=a.get("clk"))
    if a.get("pre_rate") is not None and a["unit"]:
        o["gbs"] = a["pre_rate"] * units[a["unit"]]["bytes"] / 1e9; pr = pre_ref(rp, a["unit"]); o["T_l"] = a["pre_rate"] / pr if pr else None
        o["duty"] = a.get("pre_duty"); o["busy"] = a.get("pre_busy_frac")
    if bs and (rp, bs) in ref and a.get("dec_n"):
        R = ref[(rp, bs)]; o["T_v"] = R["mean"] / a["dec_mean_us"]; o["L"] = 1 - o["T_v"]; o["e"] = a.get("exposure")
        o["p99r"] = a["dec_p99_us"] / R["med"]
        on, off = a.get("on", {}), a.get("off", {})
        o["L_on"] = 1 - R["med"] / on["med"] if on.get("n", 0) >= 20 else None
        o["L_off"] = 1 - R["med"] / off["med"] if off.get("n", 0) >= 20 else None
        o["Lm_on"] = 1 - R["mean"] / on["mean"] if on.get("n", 0) >= 20 else None
        o["Lm_off"] = 1 - R["mean"] / off["mean"] if off.get("n", 0) >= 20 else None
        o["n_on"], o["n_off"] = on.get("n", 0), off.get("n", 0)
        o["clkr"] = a["clk"] / R["clk"] if a.get("clk") and R.get("clk") else None
    return o
P = [per(a) for a in arms if not a["label"].startswith("D|")]
by = collections.defaultdict(list)
for o in P: by[o["label"].split("|", 1)[0] + "|" + o["label"].split("|", 1)[1]].append(o)
def M(label, k):
    return med([o[k] for o in by.get(label, []) if o.get(k) is not None])
print(f"# bwattr analysis: {D}\nreps {reps}, arms {len(arms)}")
print("decode refs (mean us / rep sd within rep): " + ", ".join(f"rep{rp} bs{bs} {v['mean']:.1f} ({100 * v['sd']:.1f}%) clk {v['clk']}" for (rp, bs), v in sorted(ref.items())))
print("\n## manipulation checks")
for m in manip: print(f"T {m['T']}: BT/P alone time {m['bt_time_ratio']:.2f} (0.8-1.25), LB/P ncu bytes {m['lb_byte_ratio']:.2f} (<= 0.5), LB/P time {m['lb_time_ratio']:.2f}")
for u, v in sorted(units.items()): print(f"unit {u}: {v['bytes'] / 1e6:.0f} MB/layer, alone {v['alone_ms']:.3f} ms, {v['gbs_alone']:.0f} GB/s, nsm {v['nsm']}")
for u, v in ncu.items(): print(f"ncu {u}: {v['bytes'] / 1e6:.0f} MB (rd {v['rd'] / 1e6:.0f} wr {v['wr'] / 1e6:.0f}), serial {v['dur_ns'] / 1e3:.0f} us, {v['gbs']:.0f} GB/s, byte-weighted L2 hit {v['l2hit_bytewt']:.0f}%")
print("\n## main table (median over reps)")
print("| arm | T_v | L | L_on | L_off | e | n_on/n_off | p99/ref p50 | T_l | duty | prefill GB/s in arm | clk / ref |")
print("|--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|")
for lab in sorted(by, key=lambda s: (s.split("|")[-1], s)):
    print(f"| {lab} | {f(M(lab, 'T_v'))} | {f(M(lab, 'L'))} | {f(M(lab, 'L_on'))} | {f(M(lab, 'L_off'))} | {f(M(lab, 'e'), 2)} | "
          f"{f(M(lab, 'n_on'), 0)}/{f(M(lab, 'n_off'), 0)} | {f(M(lab, 'p99r'), 2)} | {f(M(lab, 'T_l'))} | {f(M(lab, 'duty'), 3)} | {f(M(lab, 'gbs'), 0)} | {f(M(lab, 'clkr'))} |")
DU = ["1.00", "0.85", "0.70", "0.55", "0.40"]
# pre-registered statistic = median-based L_on; the mean-based Lm_on is a post-hoc addition (decode layer times are bimodal,
# so the median flips between the two modes; docs section 5)
for KEY in ("L_on", "Lm_on"):
    print(f"\n########## statistic {KEY} ##########")
    print("\n## Q1 exposure vs intensity (P family)")
    for bs in (32, 128):
        for T in (2048, 8192):
            l1 = M(f"P{T}|d1.00|bs{bs}", KEY)
            if l1 is None: continue
            rs = [(d, M(f"P{T}|d{d}|bs{bs}", KEY), M(f"P{T}|d{d}|bs{bs}", "L_off"), M(f"P{T}|d{d}|bs{bs}", "e"), M(f"P{T}|d{d}|bs{bs}", "L"),
                   M(f"P{T}|d{d}|bs{bs}", "Lm_on"), M(f"P{T}|d{d}|bs{bs}", "Lm_off")) for d in DU]
            rs = [r for r in rs if r[1] is not None]
            rel = [r[1] / l1 for r in rs]; offs = [r[2] for r in rs if r[2] is not None]
            exp_only = all(0.85 <= x <= 1.15 for x in rel) and all(x <= 0.05 for x in offs)
            mono = all(rs[i + 1][1] <= rs[i][1] + 1e-9 for i in range(len(rs) - 1))
            inten = mono and rs[-1][1] < 0.85 * l1 and rs[-1][0] == "0.40"
            v = "exposure only" if exp_only else "intensity too" if inten else "no verdict"
            lm1 = M(f"P{T}|d1.00|bs{bs}", "Lm_on")
            model = [(r[0], r[4], r[3] * lm1 + (1 - r[3]) * (r[6] or 0.0)) for r in rs if r[3] is not None and lm1 is not None]
            print(f"bs{bs} P{T}: L_on(d)/L_on(1) " + ", ".join(f"{r[0]}:{x:.2f}" for r, x in zip(rs, rel)) + "; L_off " + ", ".join(f"{r[0]}:{f(r[2])}" for r in rs)
                  + f" -> {v}; exposure model L vs e*Lm_on(1)+(1-e)*Lm_off: " + ", ".join(f"{d}:{l:.3f}/{p:.3f}" for d, l, p in model)
                  + (" -> holds" if model and all(abs(l - p) <= 0.03 for _, l, p in model) else " -> fails"))
    print("\n## Q2 channel at d = 1 (r = L_on(twin) / L_on(P))")
    for bs in (32, 128):
        for T in (2048, 8192):
            for d in DU:
                lp, lb, lt = (M(f"{x}{T}|d{d}|bs{bs}", KEY) for x in ("P", "LB", "BT"))
                if lp is None or lb is None or lt is None: continue
                rB, rL = lt / lp if lp else None, lb / lp if lp else None
                v = ("bandwidth" if rB >= 0.7 and rL <= 0.3 else "compute/residency" if rL >= 0.7 and rB <= 0.3 else "mixed" if rB >= 0.3 and rL >= 0.3
                     else "neither" if rB < 0.3 and rL < 0.3 else "no verdict")
                mm = next((m for m in manip if m["T"] == T), None)
                ok = mm and mm["lb_byte_ratio"] <= 0.5 and 0.8 <= mm["bt_time_ratio"] <= 1.25
                gp, gb = M(f"P{T}|d{d}|bs{bs}", "gbs"), M(f"BT{T}|d{d}|bs{bs}", "gbs")
                cl = [M(f"{x}{T}|d{d}|bs{bs}", "clkr") for x in ("P", "LB", "BT")]
                print(f"{'**' if d == '1.00' else ''}bs{bs} T{T} d{d}{'**' if d == '1.00' else ''}: L_on P {lp:.3f} LB {lb:.3f} BT {lt:.3f}; r_BT {rB:.2f} r_LB {rL:.2f} -> {v}"
                      f"{'' if ok else ' [manipulation insufficient]'}; in-arm GB/s P {f(gp, 0)} BT {f(gb, 0)}; clk/ref P/LB/BT {'/'.join(f(c) for c in cl)}"
                      f"{' [clock confound]' if any(c is not None and c < 0.97 for c in cl) else ''}")
    print("\n## Q3 across chunks (d = 1)")
    for bs in (32, 128):
        a2, a8 = M(f"P2048|d1.00|bs{bs}", KEY), M(f"P8192|d1.00|bs{bs}", KEY); g2, g8 = M(f"P2048|d1.00|bs{bs}", "gbs"), M(f"P8192|d1.00|bs{bs}", "gbs")
        if None in (a2, a8, g2, g8): continue
        r, gr = a8 / a2, g8 / g2
        v = "bandwidth (tracks GB/s)" if abs(r / gr - 1) <= 0.25 else "compute (>= P2048)" if a8 >= a2 else "no verdict"
        print(f"bs{bs}: L_on P8192/P2048 {r:.2f}, in-arm GB/s ratio {gr:.2f} -> {v}")
print("\n## L_on vs in-arm prefill GB/s (all arms with decode; median over reps)")
for bs in (32, 128):
    pts = sorted(((M(l, "gbs"), M(l, "L_on"), l) for l in by if l.endswith(f"bs{bs}") and M(l, "gbs") is not None and M(l, "L_on") is not None), key=lambda x: x[0])
    for g, l, lab in pts: print(f"   bs{bs} {g:7.0f} GB/s  L_on {l:.3f}  L {f(M(lab, 'L'))}  {lab}")
print("\n## Q4 pacing alone: realised duty vs throughput ratio (P alone)")
for T in (2048, 8192):
    for d in DU[1:]:
        xs = [(o["rep"], o.get("duty")) for o in by.get(f"P{T}|d{d}|alone", [])]
        rr = [a["pre_rate"] / pre_ref(a["rep"], f"P{T}") for a in arms if a["label"] == f"P{T}|d{d}|alone" and pre_ref(a["rep"], f"P{T}")]
        if rr: print(f"P{T} d{d}: rate ratio {med(rr):.3f}, realised duty {f(med([x for _, x in xs if x is not None]))}, |diff| {abs(med(rr) - med([x for _, x in xs if x is not None])):.3f}")
print("\n## B1 SM cap vs duty pacing (T_v at equal T_l, interpolated on the P duty curve)")
for bs in (32, 128):
    for T in (2048, 8192):
        for g in ("P92", "P64s", "P40"):
            lab = f"P{T}@{g}|d1.00|bs{bs}"
            if lab not in by: continue
            dl = []
            for rp in reps:
                curve = sorted((o["T_l"], o["T_v"]) for d in DU for o in by.get(f"P{T}|d{d}|bs{bs}", []) if o["rep"] == rp and o.get("T_l") and o.get("T_v"))
                x = next((o for o in by[lab] if o["rep"] == rp), None)
                if not x or not x.get("T_l") or len(curve) < 2: continue
                tl = x["T_l"]
                if tl < curve[0][0]: i = 0
                elif tl > curve[-1][0]: i = len(curve) - 2
                else: i = max(k for k in range(len(curve) - 1) if curve[k][0] <= tl)
                (x0, y0), (x1, y1) = curve[i], curve[i + 1]; yi = y0 + (y1 - y0) * (tl - x0) / (x1 - x0) if x1 != x0 else y0
                dl.append(x["T_v"] - yi)
            v = "better" if dl and all(d > 0.02 for d in dl) else "worse" if dl and all(d < -0.02 for d in dl) else "similar"
            print(f"bs{bs} {lab.split('|')[0]}: T_l {f(M(lab, 'T_l'))} T_v {f(M(lab, 'T_v'))} J {f((M(lab, 'T_l') or 0) + (M(lab, 'T_v') or 0))} "
                  f"in-arm GB/s {f(M(lab, 'gbs'), 0)}; dT_v vs duty curve per rep {[round(d, 3) for d in dl]} -> {v}")
        best = max(((M(f"P{T}|d{d}|bs{bs}", "T_l") or 0) + (M(f"P{T}|d{d}|bs{bs}", "T_v") or 0), d) for d in DU)
        print(f"bs{bs} P{T}: best duty J {best[0]:.3f} at d{best[1]}")
print("\n## B2 byte budget (same absolute R for both chunks)")
for bs in (32, 128):
    for bb in ("bb55", "bb40"):
        r = {T: (M(f"P{T}|{bb}|bs{bs}", "L"), M(f"P{T}|{bb}|bs{bs}", "T_l"), M(f"P{T}|{bb}|bs{bs}", "gbs"), M(f"P{T}|{bb}|bs{bs}", "duty")) for T in (2048, 8192)}
        if any(v[0] is None for v in r.values()): continue
        dL = abs(r[2048][0] - r[8192][0]); dT = (r[8192][1] or 0) - (r[2048][1] or 0)
        v = "adapts to shape, equal protection" if dL <= 0.03 and dT > 0.05 else "bytes not a sufficient set point" if dL > 0.03 else "no verdict"
        print(f"bs{bs} {bb}: " + "; ".join(f"P{T} L {f(x[0])} T_l {f(x[1])} GB/s {f(x[2], 0)} duty {f(x[3])}" for T, x in r.items()) + f" -> |dL| {dL:.3f}, dT_l {dT:.3f}: {v}")
