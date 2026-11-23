#!/usr/bin/env python3
"""Step 4: same budget, shared clock vs independent per-partition DVFS. Writes compare.json and prints tables.
Score: geomean throughput normalised to the same mix unbudgeted at 2900 MHz. Budget = package power minus CPU core power."""
import json, statistics as st
from dataclasses import replace
from fit import hardware, kernels
from model import VF, simulate, Tenant
from policies import POLICIES, reference, protect

MIX2 = ["ffma+triad", "ffma+gemm", "triad+gemm", "ffma+ffma", "gemm+gemm", "triad+triad"]
MIX4 = ["ffma+triad+gemm+ffma", "triad+triad+ffma+ffma", "gemm+gemm+ffma+ffma", "ffma+ffma+ffma+ffma"]
FRACS = (0.9, 0.75, 0.6, 0.45)

def mix(ks, name):
    names = name.split("+"); cu = 40 // len(names) if len(names) in (2, 4) else None
    return [ks[f"{n}_{cu}"] for n in names]

def run(ms, ks, hw, fracs=FRACS, pols=("idle", "shared", "independent")):
    rows = []
    for m in ms:
        kk = mix(ks, m); ref = reference(kk, hw)
        for fr in fracs:
            b = fr * ref.power
            row = dict(mix=m, frac=fr, budget_w=round(b, 1), ref_w=round(ref.power, 1), ref_s=round(ref.s, 3))
            for p in pols:
                c = POLICIES[p](kk, hw, b)
                row[p] = round(c.score, 4); row[p + "_knobs"] = c.knobs; row[p + "_norm"] = [round(x, 3) for x in c.norm]
            rows.append(row)
    return rows

def gain(rows, a, b):
    xs = [r[a] / r[b] - 1 for r in rows if r[b] > 0]
    return dict(mean=round(100 * st.mean(xs), 1), min=round(100 * min(xs), 1), max=round(100 * max(xs), 1), n=len(xs))

def summary(rows):
    return dict(ind_vs_idle=gain(rows, "independent", "idle"), ind_vs_shared=gain(rows, "independent", "shared"),
                shared_vs_idle=gain(rows, "shared", "idle"))

def table(rows):
    print("mix | budget(frac of ref W) | idle | shared | indep | indep/idle | indep/shared")
    for r in rows:
        i = r["independent"]
        print(f"{r['mix']:24s} {r['budget_w']:6.1f} W ({r['frac']:.2f} of {r['ref_w']:.0f}) {r['idle']:.3f} {r['shared']:.3f} {i:.3f}  "
              f"{100*(i/r['idle']-1) if r['idle'] else 0:+6.1f}% {100*(i/r['shared']-1) if r['shared'] else 0:+6.1f}%  ind={r['independent_knobs']}")

def main():
    cal = json.load(open("calib.json")); ks = kernels(cal); out = {}
    hw = hardware(cal); hw_split = replace(hw, f_split=True)
    print("# 2 partitions, F follows highest clock (conservative)")
    r2 = run(MIX2, ks, hw); table(r2); out["two"] = r2; out["two_sum"] = summary(r2)
    print(out["two_sum"])
    r2s = run(MIX2, ks, hw_split, pols=("idle", "shared", "independent")); out["two_split_sum"] = summary(r2s); out["two_split"] = r2s
    print("F split by CU:", out["two_split_sum"])
    print("# 4 partitions (coarse grid)")
    r4 = run(MIX4, ks, hw, fracs=(0.75, 0.45)); table(r4); out["four"] = r4; out["four_sum"] = summary(r4)
    print(out["four_sum"])
    # protection: tenant 0 keeps >=95% of its unbudgeted rate; how much does the neighbour keep?
    prot = []
    for m in ("ffma+gemm", "gemm+ffma", "ffma+triad", "triad+ffma", "triad+gemm", "gemm+triad"):
        kk = [ks[f"{n}_20"] for n in m.split("+")]; ref = reference(kk, hw)
        for fr in (0.9, 0.75, 0.6):
            row = dict(mix=m, frac=fr, budget_w=round(fr * ref.power, 1))
            for p in POLICIES:
                c = protect(kk, hw, fr * ref.power, p)
                row[p] = c.norm[1] if c.result else None; row[p + "_v"] = c.norm[0]
            prot.append(row)
    out["protect"] = prot
    print("# protect tenant 0 at >=95%: neighbour's normalised throughput (None = infeasible)")
    for r in prot: print(r["mix"], r["frac"], r["budget_w"], *(f"{p}={None if r[p] is None else round(r[p],3)}" for p in POLICIES))
    # shared bandwidth: what the same comparison gives with unlimited DRAM, and with tighter effective capacity
    sens = {}
    for name, h in [("C=inf", replace(hw, cap_gbs=1e9)), ("C*0.7", replace(hw, cap_gbs=hw.cap_gbs * 0.7)), ("C*0.5", replace(hw, cap_gbs=hw.cap_gbs * 0.5))]:
        sens[name] = summary(run(MIX2, ks, h, fracs=(0.75, 0.45)))
    # V-f: phi shape only (kept equal at 2900)
    base = run(MIX2, ks, hw, fracs=(0.75, 0.45)); sens["base(0.75,0.45)"] = summary(base)
    for name, vf in [("V flat (no voltage saving)", VF(1.0, 600)), ("V linear 0.64 from 600", VF(0.64, 600)),
                     ("V 0.8 knee 2000", VF(0.8, 2000)), ("V 0.5 knee 1400", VF(0.5, 1400))]:
        sens[name] = summary(run(MIX2, ks, replace(hw, vf=vf), fracs=(0.75, 0.45)))
    for name, over in [("VR 90%", dict(vr_eff=0.9)), ("VR 82%", dict(vr_eff=0.82)), ("VR 76%", dict(vr_eff=0.76)),
                       ("xing 2%", dict(xing=0.02)), ("xing 5%", dict(xing=0.05)), ("xing 10%", dict(xing=0.1)),
                       ("retune 1%", dict(retune_loss=0.01)), ("retune 5%", dict(retune_loss=0.05)),
                       ("all: VR82 xing5 retune1", dict(vr_eff=0.82, xing=0.05, retune_loss=0.01)),
                       ("all: VR76 xing10 retune5", dict(vr_eff=0.76, xing=0.1, retune_loss=0.05))]:
        sens[name] = summary(run(MIX2, ks, replace(hw, **over), fracs=(0.75, 0.45)))
    out["sensitivity"] = sens
    print("# sensitivity (mixes of 2, budgets .75/.45): mean[min,max]% indep vs shared | indep vs idle")
    for n, s in sens.items():
        a, b = s["ind_vs_shared"], s["ind_vs_idle"]
        print(f"{n:30s} {a['mean']:+6.1f} [{a['min']:+6.1f},{a['max']:+6.1f}] | {b['mean']:+6.1f} [{b['min']:+6.1f},{b['max']:+6.1f}]")
    json.dump(out, open("compare.json", "w"), indent=1)

if __name__ == "__main__":
    main()
