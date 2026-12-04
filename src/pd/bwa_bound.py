"""bwa_bound.py -- "bandwidth + SM" roofline upper bound of equal-value J = T_v + T_l per G2 pair (MEASURE "BWA 上限分析").
usage: python bwa_bound.py [G2 dir, default results/yld/yk13_971170]
(G1/G1b arms 970667/970823 are not used for C_max: their victims run duty-cycled (40/60 %), so victim GB/s and load GB/s
of an arm are not concurrent and their sum is not a DRAM total.)

Per pair (victim v, pressurer family f), T's are progress ratios vs each kernel's alone rate on the whole card (as in G2).
  DRAM per unit T:  B_v = victim chunk bytes / alone chunk time (graph; model bytes = real for the stream / KV / weight reads);
                    B_l = family rung-0 chunk bytes / alone time; pmoe x alpha 1.554 (ncu bytes / model bytes, 962527).
  (i)   T_v B_v + T_l B_l <= C_max, C_max = highest total DRAM rate measured in the same job (any fixed arm, contention run or
        alone chunk).
  (ii)  SM: two proxies (no ncu issue-active / achieved-occupancy data exists for these kernels):
        P1 per-SM delivery ceiling: a kernel at rate T B needs T B / b SMs, b = measured GB/s per SM when SM-limited:
           stream LDG 155 (X1 847237), v6 decode attention 79.5 (850676, 40 SM), fused_moe 58 (48 SM, X2); pmoe uses 58
           (fused_moe family, prefill shapes not measured: [inference]).  sum_i T_i B_i / (132 b_i) <= 1.
        P2 resident slots: every kernel's grid alone covers all 132 SMs, so sum_i T_i <= 1 (time-sharing of a full card).
  (iii) T_i <= 1.
  LP in 2 variables: evaluated on the vertices of the feasible polygon.
Reports per pair: contention J, BWA v5.1 J (the v5+lag arm of 971170, eq cells), best fixed rung, bandwidth-only bound,
bandwidth + SM bound (P1), the P2 bound, and the DRAM / SM utilisation at the best fixed rung.
"""
import itertools, json, re, statistics as st, sys, os

ALPHA = 1.554
NSM = 132
B_SM = {"s8x4": 155.0, "stream": 155.0, "v6_128": 79.5, "moe_128": 58.0, "pmoe": 58.0}
R0 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../results/yld")


def lp(Bv, Bl, C, sv=None, sl=None, both_le1=False):
    """max Tv + Tl s.t. Tv Bv + Tl Bl <= C, sv Tv + sl Tl <= 1 (if given), Tv + Tl <= 1 (if both_le1), 0 <= T <= 1."""
    cons = [(Bv, Bl, C)]
    if sv is not None: cons.append((sv, sl, 1.0))
    if both_le1: cons.append((1.0, 1.0, 1.0))
    lines = cons + [(1, 0, 1), (0, 1, 1), (-1, 0, 0), (0, -1, 0)]
    best = (0.0, 0.0, 0.0)
    for (a1, b1, c1), (a2, b2, c2) in itertools.combinations(lines, 2):
        det = a1 * b2 - a2 * b1
        if abs(det) < 1e-12: continue
        x = (c1 * b2 - c2 * b1) / det; y = (a1 * c2 - a2 * c1) / det
        if all(a * x + b * y <= c + 1e-9 for a, b, c in lines) and x + y > best[0]: best = (x + y, x, y)
    return best


def main():
    D = sys.argv[1] if len(sys.argv) > 1 else f"{R0}/yk13_971170"
    R = [json.loads(l) for l in open(f"{D}/ybw.jsonl")]
    log = open(f"{D}/ybw.log").read()
    cal = next(r for r in R if r.get("kind") == "g2cal")
    BV = {}
    for v in ("s8x4", "v6_128", "moe_128"):
        m = re.search(rf"victim {v}: graph of (\d+) calls \(eager ([\d.]+) us, (\d+) GB/s eager\)", log)
        BV[v] = int(m[1]) * float(m[2]) * 1e-6 * float(m[3]) * 1e9 / (cal["victims"][v] * 1e-3) / 1e9
    BL = {"stream": cal["chunks"]["inf"]["bytes"] / cal["chunks"]["inf"]["alone_ms"] / 1e6,
          "pmoe": ALPHA * cal["chunks"]["pmoe"]["bytes"] / cal["chunks"]["pmoe"]["alone_ms"] / 1e6}
    good = lambda recs: [a for a in recs[2:] if a[4] is not None and a[5] is not None and not (len(a) > 9 and a[9])]
    FIX = {}; CONT = {}
    for r in R:
        if r.get("kind") == "g2fix":
            g = good(r["recs"]); FIX.setdefault((r["victim"], r["fam"]), {}).setdefault(r["rung"], []).append(
                (st.mean(a[4] for a in g), st.mean(a[5] for a in g), r["load"]))
        if r.get("kind") == "g2cont":
            g = good(r["recs"]); CONT.setdefault((r["victim"], r["fam"]), []).append((st.mean(a[4] for a in g), st.mean(a[5] for a in g)))
    tot = lambda v, f, tv, tl: tv * BV[v] + tl * BL[f]
    cands = [(tot(v, f, x[0], x[1]), f"{v}|{f} {x[2]}") for (v, f), d in FIX.items() for xs in d.values() for x in xs]
    cands += [(tot(v, f, x[0], x[1]), f"{v}|{f} contention") for (v, f), xs in CONT.items() for x in xs]
    cands += [(BV[v], f"{v} alone") for v in BV] + [(BL[f], f"{f} alone") for f in BL]
    C, Cw = max(cands)
    print(f"# {D}\n# DRAM per unit T (GB/s): victims " + ", ".join(f"{k} {x:.0f}" for k, x in BV.items())
          + "; pressurers " + ", ".join(f"{k} {x:.0f}" for k, x in BL.items()) + f" (pmoe x alpha {ALPHA})")
    print(f"# C_max = {C:.0f} GB/s ({Cw}); per-SM ceilings (GB/s/SM) {B_SM}")
    an = open(f"{D}/ybw_an.txt").read()
    print("\n| pair | contention | BWA v5.1 | best fixed | BW-only bound | BW+SM bound (P1) | P2 (sum T <= 1) | at best fixed: DRAM / C_max, SM (P1) | binding at the bound |")
    print("|--|--|--|--|--|--|--|--|--|")
    out = []
    for (v, f) in sorted(FIX):
        d = FIX[(v, f)]
        TM = {i: (st.mean(x[0] for x in xs), st.mean(x[1] for x in xs), xs[0][2]) for i, xs in d.items()}
        Tc = (st.mean(x[0] for x in CONT[(v, f)]), st.mean(x[1] for x in CONT[(v, f)]))
        Jc = Tc[0] + Tc[1]
        bi = max(TM, key=lambda i: TM[i][0] + TM[i][1]); Jf = TM[bi][0] + TM[bi][1]
        gains = [float(m[1]) for m in re.finditer(rf"rep \d {re.escape(v)}\s*\|{f}\s+v5\+lag\s+eq\s+gain\s+(\S+)%", an)]
        Jb = Jc * (1 + st.mean(gains) / 100) if gains else float("nan")
        sv = BV[v] / (NSM * B_SM[v]); sl = BL[f] / (NSM * B_SM[f])
        jb, _, _ = lp(BV[v], BL[f], C)
        js, xs_, ys_ = lp(BV[v], BL[f], C, sv, sl)
        j2, _, _ = lp(BV[v], BL[f], C, both_le1=True)
        du = tot(v, f, *TM[bi][:2]) / C; su = sv * TM[bi][0] + sl * TM[bi][1]
        bind = "SM" if js < jb - 1e-6 else ("DRAM" if tot(v, f, xs_, ys_) >= C - 1e-6 else "T<=1")
        print(f"| {v}｜{f} | {Jc:.3f} | {Jb:.3f} | {Jf:.3f}（{TM[bi][2]}） | {jb:.3f} | {js:.3f} | {j2:.3f} | {du:.2f}, {su:.2f} | {bind} |")
        out.append(dict(pair=f"{v}|{f}", cont=Jc, bwa=Jb, fixed=Jf, fixed_rung=TM[bi][2], bw=jb, bwsm=js, p2=j2, dram_util=du, sm_util=su,
                        sv=sv, sl=sl, Tv_best=TM[bi][0], Tl_best=TM[bi][1], bind=bind))
    json.dump(dict(C=C, Cw=Cw, BV=BV, BL=BL, rows=out), open(f"{R0}/bwa_g0/bound_{os.path.basename(D.rstrip('/'))}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
