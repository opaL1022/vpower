"""yld_slice_an.py -- analysis for yld_slice.py (pre-registration: pd/MEASURE.md "只切時間：Tally 型 prefill kernel 切片 vs 有界讓路 Y").
usage: python yld_slice_an.py DIR   (reads DIR/ys.jsonl)
Per prefill shape pc: solo prefill cost per call (median of reps) for stock / Y / Ymain / S<N>, overhead vs stock, noise floor =
relative spread of the stock solo arm over reps. Per (pc, decode cfg): decode lat p99 / solo_D lat p50 (same rep), react p50/p99,
prefill per call while decode runs, in-burst SM MHz from the clk "victim" (same pc, same prefill kind).
Verdict (pre-registered, judged at pc = 0:2048 only; 4096 / 16384 reported with the same formula):
  slicing beats Y  <=>  some N with (a) solo overhead o_S <= 0.5 * o_Y and (b) for every real decode cfg, S p99 (us, median of reps)
  <= 1.10 x Y p99, and (c) all S checks bitwise (n_bad == 0)."""
import json, statistics as st, sys
from collections import defaultdict
D = sys.argv[1]
R = [json.loads(l) for l in open(f"{D}/ys.jsonl")]
REPS = sorted({r["rep"] for r in R})
def md(x):
    x = [v for v in x if v is not None]; return st.median(x) if x else None
def f(x, p=2): return "—" if x is None else f"{x:.{p}f}"
def key(r): return (r["label"], tuple(r["pc"]) if r["pc"] else None, (r["dc"] if r["dc"] == "clk" else tuple(r["dc"])) if r["dc"] else None)
A = defaultdict(dict)
for r in R: A[key(r)][r["rep"]] = r
PCS = sorted({k[1] for k in A if k[1]})
DCS = sorted({k[2] for k in A if k[2] and k[2] != "clk"})
KINDS = [k for k in ["stock0", "Y0", "Ymain0", "S2", "S4", "S8", "S16"] if any(x[0] in (f"solo_P_{k}", f"PD_{k}") for x in A)]
PDK = [k for k in KINDS if k != "Ymain0"]
nbad = sum(r.get("n_bad", 0) or 0 for r in R); nchk = sum(r.get("n_checked", 0) or 0 for r in R)
print(f"in-bench bitwise checks: {nchk} checked, {nbad} bad (all kinds)")
for k in KINDS:
    b = sum(r.get("n_bad", 0) or 0 for r in R if r["label"].endswith("_" + k)); c = sum(r.get("n_checked", 0) or 0 for r in R if r["label"].endswith("_" + k))
    print(f"  {k}: {c} checked, {b} bad")
SOLO = {}
print("\n== solo prefill: us per call (median of reps) [rep values]; overhead vs stock0")
for pc in PCS:
    vals = {k: [(A[(f"solo_P_{k}", pc, None)].get(r) or {}).get("pre_span_per_call") for r in REPS] for k in KINDS}
    st0 = md(vals["stock0"]); s0 = [v for v in vals["stock0"] if v]
    noise = (max(s0) - min(s0)) / st0 if len(s0) > 1 else None
    SOLO[pc] = dict(stock=st0, noise=noise)
    print(f"  pc {pc}: noise floor (stock0 rep spread / median) {f(noise, 3)}")
    for k in KINDS:
        m = md(vals[k]); SOLO[pc][k] = m
        print(f"    {k:7s} {f(m, 1):>8s} us  [{', '.join(f(v, 1) for v in vals[k])}]  x{f(m / st0 if m and st0 else None, 3)}")
CLK = {}
print("\n== in-burst SM clock (clk victim, MHz p50, median of reps) and tiny-kernel reaction: lat p99 / react p99 (us)")
sd = md([(A[("solo_D", None, "clk")].get(r) or {}).get("clk_MHz_p50") for r in REPS]); CLK[None] = sd
print(f"  solo: {f(sd, 0)} MHz")
for pc in PCS:
    out = []
    for k in PDK:
        x = A.get((f"PD_{k}", pc, "clk"), {})
        mh = md([(x.get(r) or {}).get("clk_MHz_p50") for r in REPS]); CLK[(pc, k)] = mh
        out.append(f"{k} {f(mh, 0)} MHz, {f(md([(x.get(r) or {}).get('lat_p99') for r in REPS]), 1)}/{f(md([(x.get(r) or {}).get('react_p99') for r in REPS]), 1)}")
    print(f"  pc {pc}: " + "; ".join(out))
T = {}
print("\n== decode under prefill: p99/solo-p50 (clock-normalized) | lat p99 us | react p50/p99 us | prefill us/call in PD (x solo stock)")
for pc in PCS:
    for dc in DCS:
        sol = {r: (A[("solo_D", None, dc)].get(r) or {}).get("lat_p50") for r in REPS}
        print(f"  pc {pc} dc {dc}: solo_D p50 {f(md(sol.values()), 1)} us")
        for k in PDK:
            x = A.get((f"PD_{k}", pc, dc), {})
            rat = md([(x[r]["lat_p99"] / sol[r]) if r in x and sol.get(r) else None for r in REPS])
            p99 = md([(x.get(r) or {}).get("lat_p99") for r in REPS])
            rp50 = md([(x.get(r) or {}).get("react_p50") for r in REPS]); rp99 = md([(x.get(r) or {}).get("react_p99") for r in REPS])
            ppc = md([(x.get(r) or {}).get("pre_span_per_call") for r in REPS])
            mh = CLK.get((pc, k)); nrm = rat * mh / CLK[None] if rat and mh and CLK[None] else None
            T[(pc, dc, k)] = dict(rat=rat, p99=p99, rp99=rp99, nrm=nrm)
            print(f"    {k:7s} {f(rat):>6s} ({f(nrm)}) | {f(p99, 1):>7s} | {f(rp50, 1)}/{f(rp99, 1)} | {f(ppc, 1)} (x{f(ppc / SOLO[pc]['stock'] if ppc and SOLO[pc]['stock'] else None)})")
print("\n== pre-registered verdict (judged at pc (0, 2048); others reported with the same formula)")
for pc in PCS:
    oY = SOLO[pc].get("Y0") / SOLO[pc]["stock"] - 1 if SOLO[pc].get("Y0") and SOLO[pc]["stock"] else None
    res = []
    for k in [k for k in PDK if k.startswith("S")]:
        oS = SOLO[pc].get(k) / SOLO[pc]["stock"] - 1 if SOLO[pc].get(k) and SOLO[pc]["stock"] else None
        cost = oS is not None and oY is not None and oS <= 0.5 * oY
        rows = [(dc, T.get((pc, dc, k), {}).get("p99"), T.get((pc, dc, "Y0"), {}).get("p99")) for dc in DCS]
        p99ok = all(s is not None and y is not None and s <= 1.10 * y for _, s, y in rows)
        rows_n = [(T.get((pc, dc, k), {}).get("nrm"), T.get((pc, dc, "Y0"), {}).get("nrm")) for dc in DCS]
        p99ok_n = all(s is not None and y is not None and s <= 1.10 * y for s, y in rows_n)
        bad = sum(r.get("n_bad", 0) or 0 for r in R if r["label"].endswith("_" + k) and r.get("pc") and tuple(r["pc"]) == pc)
        ok = cost and p99ok and bad == 0
        near_noise = oS is not None and oY is not None and SOLO[pc]["noise"] is not None and abs(oS - 0.5 * oY) < SOLO[pc]["noise"]
        res.append(ok)
        print(f"  pc {pc} {k}: o_S {f(oS, 3)} vs 0.5*o_Y {f(0.5 * oY if oY is not None else None, 3)} -> cost {cost}{' (within noise floor)' if near_noise else ''}; "
              f"p99 S/Y " + ", ".join(f"{dc}: {f(s / y if s and y else None, 3)}" for dc, s, y in rows) + f" -> p99 {p99ok} (clock-normalized {p99ok_n}); bad {bad} => {'PASS' if ok else 'fail'}")
    tag = "切片優於 Y" if any(res) else "否"
    print(f"  => pc {pc}: {tag}{'   <-- PRIMARY' if pc == (0, 2048) else ''}")
