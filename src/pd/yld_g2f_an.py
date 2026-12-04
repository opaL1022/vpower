"""yld_g2f_an.py -- analysis of yld_g2f.py (pre-registration pd/MEASURE.md "BWA G2f"); copied from yld_g2d_an.py (not modified).
Arms final, finalb. Adds the pre-registered decision on candidate (b) (focus cells, cascade cell). (G2d text follows)
Arms final, b, beaverA (fb run on the GPU; eq / Dhi = its fixed setting, the last rung of the T_v-sorted long ladder, scored from
the fixed arms with nf 0). Yardstick unchanged: fb scored with the contention-state weight for every arm.
usage: python yld_g2c_an.py DIR. Arms v51L, b; weights eq, Dhi, fb; "part" is a fixed setting (g2fix); oracle_all = long ladder + part.
(G2b text follows)
Same yardstick as G2 (yld_g2_an.py): per window J = w_v T_v + w_l T_l; fb cells use the contention-state weights (1 / (SLO_X T_v,cont), 1).
Fixed arms (rungs, partition, Y alone) are evaluated under each weight trajectory from their window times (eq, Dhi constant; sw200 by
t_ms; fb constant). gain = J / J_cont - 1, J_cont from the two full-length contention runs; nf as G2; pass if gain >= -max(nf, eps 0.0005).
oracle_L = best fixed rung of the long ladder, oracle_O = best fixed rung of the original ladder; retention = gain / oracle gain (> 0.5 %).
Placement (f): pm@64c vs pm@64s fixed rungs (T_v, T_l, J_eq), per victim.
Physical bound: BW-only bound for J_eq from results/yld/bwa_g0/bound_971170.txt (equal weights), printed next to J_eq of each arm."""
import json, math, statistics as st, sys
from collections import defaultdict
D = sys.argv[1]; EPS = 0.0005
R = [json.loads(l) for l in open(f"{D}/ybw.jsonl")]
for k in ("gate", "side", "switchcheck", "g2ccfg", "g2bgc", "g2bgraphplace", "g2bconc", "g2bY", "stop"):
    for x in (r for r in R if r.get("kind") == k): print(f"{k}: " + json.dumps({a: b for a, b in x.items() if a != "kind"})[:900])
for x in (r for r in R if r.get("kind") == "ygate"): print(f"ygate: {x['mode']} ok {x['ok']} launches {x['launches']} yields {x['yields']} cov {x['cov_min']}..{x['cov_max']}")
cal = next((r for r in R if r.get("kind") == "g2cal"), {}); VAL = cal.get("victims", {}); SLOX = cal.get("slo_x", 2.0)
FAMO, FAML = cal.get("famo", {}), cal.get("faml", {})
BOUND = {("moe_128", "pmoe"): (1.035, 1.050, 1.708), ("moe_128", "stream"): (0.937, 0.996, 1.280), ("s8x4", "pmoe"): (0.988, 0.992, 1.550),
         ("s8x4", "stream"): (1.029, 1.034, 1.068), ("v6_128", "pmoe"): (1.130, 1.131, 1.597), ("v6_128", "stream"): (0.983, 1.017, 1.143)}
FIX = defaultdict(dict); RUN = defaultdict(dict); CONT = defaultdict(dict); ARM = defaultdict(dict); LAD = {}
for r in R:
    key = (r.get("rep"), r.get("victim"), r.get("fam"))
    if r.get("kind") == "g2fix": FIX[key][r["load"]] = r["recs"]
    if r.get("kind") == "g2run": RUN[key][(r["ctrl"], r["wk"])] = r
    if r.get("kind") == "g2cont": CONT[key][r["idx"]] = r["recs"]
    if r.get("kind") == "g2arm": ARM[key][r["arm"]] = r["recs"]
    if r.get("kind") == "g2lad": LAD[key] = r
def good(recs, drop=0): return [a for a in recs[drop:] if a[4] is not None and a[5] is not None and not a[9]]
def se(x): return st.pstdev(x) / math.sqrt(len(x)) if len(x) > 1 else 0.0
def wfix(wk, t, wfb):
    if wk == "eq": return (1.0, 1.0)
    if wk == "Dhi": return (1.0, 0.2)
    if wk == "sw200": return (1.0, 0.2) if int(t // 200.0) % 2 == 0 else (0.2, 1.0)
    return wfb
WK = ["eq", "Dhi", "fb"]
OUT = defaultdict(list)       # (v, fam, arm, wk) -> [(gain, nf, ret_L, ret_O, ogL, ogO, Jeq)]
PLACE = defaultdict(list)
print("\n== fixed rungs per rep: T_v / T_l (mean, first 2 windows dropped)")
for key in sorted(FIX, key=str):
    F = FIX[key]
    print(f"-- rep {key[0]} {key[1]}|{key[2]}: " + "  ".join(f"{n} {st.mean(a[4] for a in good(r, 2)):.3f}/{st.mean(a[5] for a in good(r, 2)):.3f}" for n, r in F.items() if good(r, 2))
          + (f"\n   long ladder order: {LAD[key]['long']}" if key in LAD else ""))
    if "pm@64s" in F and "pm@64c" in F and good(F["pm@64s"], 2) and good(F["pm@64c"], 2):
        s_ = [st.mean(a[i] for a in good(F["pm@64s"], 2)) for i in (4, 5)]; c_ = [st.mean(a[i] for a in good(F["pm@64c"], 2)) for i in (4, 5)]
        PLACE[key[1]].append((s_, c_))
for key in sorted(RUN.keys() | ARM.keys(), key=str):
    rep, v, fam = key; F = {n: good(r, 2) for n, r in FIX[key].items() if good(r, 2)}
    TM = {n: (st.mean(a[4] for a in g), st.mean(a[5] for a in g)) for n, g in F.items()}
    CR = [good(CONT[key][j], 2) for j in sorted(CONT.get(key, {}))]; CR = [c for c in CR if c]
    if not CR or FAML.get(fam, [None])[0] not in TM: continue
    TC = [(st.mean(a[4] for a in c), st.mean(a[5] for a in c)) for c in CR]; Tc = (st.mean(t[0] for t in TC), st.mean(t[1] for t in TC))
    wfb = (1.0 / (SLOX * Tc[0]), 1.0)
    runs = [((c, wk), r["recs"], None) for (c, wk), r in RUN[key].items()] + [((a, wk), recs, True) for a, recs in ARM[key].items() for wk in WK]
    for (arm, wk), recs, isfixed in runs:
        g = good(recs)
        if not g: continue
        if isfixed or wk == "fb": W = [wfix(wk, a[0], wfb) for a in g]
        else: W = [(a[2], a[3]) for a in g]
        jc = [w[0] * a[4] + w[1] * a[5] for w, a in zip(W, g)]; Jc = st.mean(jc)
        Jcont = st.mean(w[0] * Tc[0] + w[1] * Tc[1] for w in W)
        Jci = [st.mean(w[0] * t[0] + w[1] * t[1] for w in W) for t in TC]
        Jr = {n: st.mean(w[0] * t[0] + w[1] * t[1] for w in W) for n, t in TM.items()}
        J0 = Jr[FAML[fam][0]]
        ogL = max(Jr[n] for n in FAML[fam] + ["part"] if n in Jr) / J0 - 1; ogO = max(Jr[n] for n in FAML[fam] if n in Jr) / J0 - 1
        wm = (st.mean(w[0] for w in W), st.mean(w[1] for w in W))
        sec = se([wm[0] * b[4] + wm[1] * b[5] for c in CR for b in c])
        nf = max(2 * math.sqrt(se(jc) ** 2 + sec ** 2), (max(Jci) - min(Jci)) if len(Jci) > 1 else 0.0) / Jcont
        gain = Jc / Jcont - 1
        jeq = st.mean(a[4] + a[5] for a in g)
        OUT[(v, fam, arm, wk)].append((gain, nf, gain / ogL if ogL > 0.005 else None, gain / ogO if ogO > 0.005 else None, ogL, ogO, jeq))
        if False:      # once per key: Beaver eq / Dhi from the fixed arms
            for wk2, W2 in (("eq", (1.0, 1.0)), ("Dhi", (1.0, 0.2))):
                Jr2 = {n_: W2[0] * t[0] + W2[1] * t[1] for n_, t in TM.items()}; J02 = Jr2[FAML[fam][0]]
                og2 = max(Jr2[n_] for n_ in FAML[fam] + ["part"] if n_ in Jr2) / J02 - 1; bl = LAD[key]["long"][-1]
                if bl in Jr2:
                    g2_ = Jr2[bl] / J02 - 1
                    OUT[(v, fam, "beaverA", wk2)].append((g2_, 0.0, g2_ / og2 if og2 > 0.005 else None, None, og2, og2, 0.0))
        if not isfixed or wk == "eq":
            print(f"   rep {rep} {v:8s}|{fam:6s} {arm:8s} {wk:5s} gain {gain * 100:+6.2f}% [nf {nf * 100:.2f}%] oracleL {ogL * 100:+6.2f}% oracleO {ogO * 100:+6.2f}% "
                  f"-> {'PASS' if gain >= -max(nf, EPS) else 'FAIL'}  J_eq-units {jeq:.3f}")
print("\n== per pair: median over weights and reps (gain %, retention vs oracle_L / oracle_O), verdict count, J_eq-units vs physical bound")
ARMS = ["final", "finalb"]
print("| pair | oracle long ladder | oracle long+part | " + " | ".join(ARMS) + " | contention J_eq / best fixed (G2) / BW bound |")
print("|--|--|--|" + "--|" * len(ARMS) + "--|")
RANK = defaultdict(list)
for v in ("s8x4", "v6_128", "moe_128"):
    for fam in ("stream", "pmoe"):
        xs = {a: [x for wk in WK for x in OUT.get((v, fam, a, wk), [])] for a in ARMS}
        allx = [x for a in ARMS for x in xs[a]]
        if not allx: continue
        ogO = st.median(x[5] for x in allx); ogL = st.median(x[4] for x in allx)
        cells = []
        for a in ARMS:
            if not xs[a]: cells.append("—"); continue
            gm = st.median(x[0] for x in xs[a]); rl = [x[2] for x in xs[a] if x[2] is not None]; ro = [x[3] for x in xs[a] if x[3] is not None]
            fails = sum(1 for x in xs[a] if x[0] < -max(x[1], EPS))
            cells.append(f"{gm * 100:+.2f}% (ret all {st.median(rl) if rl else float('nan'):.2f}, ret long {st.median(ro) if ro else float('nan'):.2f}; fail {fails}/{len(xs[a])})")
            RANK[(v, fam)].append((gm, a))
        b = BOUND.get((v, fam), (None, None, None))
        print(f"| {v}｜{fam} | {ogO * 100:+.2f}% | {ogL * 100:+.2f}% | " + " | ".join(cells) + f" | {b[0]} / {b[1]} / {b[2]} |")
for wk0 in WK:
    print(f"\n== weights {wk0}: mean over reps (gain; retention vs oracle long+part; fails)")
    for v in ("s8x4", "v6_128", "moe_128"):
        for fam in ("stream", "pmoe"):
            row = []
            for a_ in ARMS:
                xs_ = OUT.get((v, fam, a_, wk0), [])
                if not xs_: row.append("—"); continue
                g_ = st.mean(x[0] for x in xs_); og_ = st.mean(x[4] for x in xs_)
                row.append(f"{a_} {g_ * 100:+.2f}% (r {g_ / og_ if og_ > 0.005 else float('nan'):.2f}, fail {sum(1 for x in xs_ if x[0] < -max(x[1], EPS))})")
            if any(OUT.get((v, fam, a2, wk0)) for a2 in ARMS): print(f"   {v}|{fam}: oracle {st.mean(x[4] for x in OUT.get((v, fam, ARMS[0], wk0), [(0, 0, 0, 0, 0, 0, 0)])) * 100:+.2f}%  " + "  ".join(row))
print("\n== ranking per pair (median gain over weights and reps, same yardstick)")
for k, xs in RANK.items(): print(f"   {k[0]}｜{k[1]}: " + " > ".join(f"{a} {g * 100:+.2f}%" for g, a in sorted(xs, reverse=True)))
print("\n== distance to the physical bound (equal weights; J in T units): oracle_L J_eq vs BW-only bound (971170 table)")
for v in ("s8x4", "v6_128", "moe_128"):
    for fam in ("stream", "pmoe"):
        Js = [st.mean(a[4] + a[5] for a in good(FIX[k][n], 2)) for k in FIX if k[1] == v and k[2] == fam for n in FAML.get(fam, []) if n in FIX[k] and good(FIX[k][n], 2)]
        b = BOUND.get((v, fam))
        if Js and b: print(f"   {v}｜{fam}: best fixed long-ladder J_eq {max(Js):.3f}, BW bound {b[2]:.3f} -> gap {b[2] - max(Js):.3f} ({(b[2] - max(Js)) / b[2] * 100:.0f}% of the bound)")
print("\n== placement effect (f): pmoe on 64 SMs concentrated (one side, 4 GPCs) vs spread (8 GPCs, 32/32), fixed rungs")
for v, xs in PLACE.items():
    dv = st.mean(c[0] - s[0] for s, c in xs); dl = st.mean(c[1] - s[1] for s, c in xs)
    print(f"   victim {v}: T_v spread {st.mean(s[0] for s, _ in xs):.3f} conc {st.mean(c[0] for _, c in xs):.3f} (d {dv:+.3f}); "
          f"T_l spread {st.mean(s[1] for s, _ in xs):.3f} conc {st.mean(c[1] for _, c in xs):.3f} (d {dl:+.3f}); J_eq d {dv + dl:+.3f}  (n {len(xs)})")

print("\n== G2f pre-registered decision on (b): oracle~0 cells (lower-bound fails / runs) and the cascade cell s8x4|pmoe eq")
FOC = [("s8x4", "stream", "eq"), ("v6_128", "pmoe", "eq"), ("v6_128", "pmoe", "fb")]
tot = {}
for arm in ("final", "finalb"):
    f_ = 0; n_ = 0; parts = []
    for v, fam, wk in FOC:
        xs = OUT.get((v, fam, arm, wk), []); fl = sum(1 for x in xs if x[0] < -max(x[1], EPS)); f_ += fl; n_ += len(xs)
        parts.append(f"{v}|{fam} {wk} {fl}/{len(xs)} (mean {st.mean(x[0] for x in xs) * 100 if xs else float('nan'):+.3f}%, worst {min((x[0] for x in xs), default=float('nan')) * 100:+.3f}%)")
    xs = OUT.get(("s8x4", "pmoe", arm, "eq"), [])
    casc = sum(1 for x in xs if x[4] > 0.02 and x[0] < x[4] / 2)
    tot[arm] = (f_, n_, st.mean(x[0] for x in xs) if xs else float("nan"), casc, len(xs))
    print(f"   {arm:7s}: " + "; ".join(parts) + f" | total fails {f_}/{n_} | s8x4|pmoe eq mean {tot[arm][2] * 100:+.2f}% cascade {casc}/{len(xs)}")
if all(k in tot for k in ("final", "finalb")):
    fa, fb_ = tot["final"], tot["finalb"]
    adopt = fb_[0] <= fa[0] + 1 and fb_[2] > fa[2]
    print(f"   decision: (b) fails {fb_[0]} vs final {fa[0]} (allowed <= +1) and s8x4|pmoe eq {fb_[2] * 100:+.2f}% vs {fa[2] * 100:+.2f}% -> {'ADOPT (b)' if adopt else 'do NOT adopt (b)'}")
