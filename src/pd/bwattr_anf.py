"""f-set analysis (docs section 5.5): SM floors vs duty pacing / Y yields at matched protection.
T_v = decode layer rate in the arm / whole-card decode alone rate (same rep; yields included, so dec_rate not layer time);
T_l = prefill layer rate / P<T> whole-card alone rate (same rep)."""
import json, sys, statistics as st, collections
d = sys.argv[1]
A = [r for r in map(json.loads, open(f"{d}/ba_main.jsonl")) if r.get("kind") == "arm"]
REF = collections.defaultdict(list); PAL = collections.defaultdict(list)
for a in A:
    if a["label"].startswith("D|") and not a.get("dvar"): REF[(a["rep"], a["bs"])].append(a["dec_rate"])
    if a["label"].endswith("|d1.00|alone"): PAL[(a["rep"], a["unit"])].append(a["pre_rate"])
REF = {k: st.mean(v) for k, v in REF.items()}; PAL = {k: st.mean(v) for k, v in PAL.items()}
TV, TL = {}, {}
for a in A:
    k = (a["rep"], a["label"])
    if a["bs"] and a.get("dec_rate"): TV[k] = a["dec_rate"] / REF[(a["rep"], a["bs"])]
    if a["unit"] and a.get("pre_rate"):
        T = a["unit"][1:].split("@")[0]; TL[k] = a["pre_rate"] / PAL[(a["rep"], f"P{T}")]
reps = sorted({a["rep"] for a in A})
med = lambda x: st.median(x) if x else float("nan")
def interp(xs, ys, x):   # piecewise-linear on the curve sorted by xs; None outside its range
    p = sorted(zip(xs, ys))
    if not p or x < p[0][0] or x > p[-1][0]: return None
    for (x0, y0), (x1, y1) in zip(p, p[1:]):
        if x0 <= x <= x1: return y0 if x1 == x0 else y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return p[0][1]
def verdict(ds):
    if any(v is None for v in ds): return "out of range"
    return "better" if all(v > 0.02 for v in ds) else "worse" if all(v < -0.02 for v in ds) else "similar"
print("decode confinement alone (T_v of decode in its own context, prefill idle):")
for bs in (32, 128):
    print(f"  bs{bs}: " + ", ".join(f"{dn} {med([TV.get((r, f'Dc|bs{bs}|{dn}')) for r in reps if (r, f'Dc|bs{bs}|{dn}') in TV]):.3f}" for dn in ("D40", "D68", "D92")))
summ = collections.defaultdict(dict)
for T in (2048, 8192):
    for bs in (32, 128):
        print(f"\n## T{T} bs{bs}")
        lab = lambda x: f"P{T}{x}|bs{bs}"
        pts = lambda labs, r: [(TV[(r, l)], TL[(r, l)]) for l in labs if (r, l) in TV and (r, l) in TL]
        duty = [lab(f"|d{dd:.2f}") for dd in (1.0, 0.85, 0.70, 0.55, 0.40)]; yl = [lab("|d1.00")] + [lab(f"|Y{k}") for k in (4, 2, 1)]
        J0 = {r: TV[(r, duty[0])] + TL[(r, duty[0])] for r in reps}
        for l in duty + yl[1:]:
            print(f"  {l:24s} T_v {med([TV[(r, l)] for r in reps]):.3f} T_l {med([TL[(r, l)] for r in reps]):.3f} J-J0 {med([TV[(r, l)] + TL[(r, l)] - J0[r] for r in reps]):+.3f}")
        for pn, dn in (("P92", "D40"), ("P64s", "D68"), ("P40", "D92")):
            for kind, l in (("decode floor, dec whole card", lab(f"@{pn}|dfull")), ("decode floor, hard partition", lab(f"@{pn}|{dn}")),
                            ("prefill floor (dec in " + dn + ")", lab(f"|{dn}"))):
                ds, js = [], []
                for r in reps:
                    tv, tl = TV[(r, l)], TL[(r, l)]; js.append(tv + tl - J0[r])
                    if kind.startswith("decode"):
                        P = pts(duty, r); x = interp([p[0] for p in P], [p[1] for p in P], tv)
                        if x is None and tv > max(p[0] for p in P): x = max(P)[1] if tl >= max(P)[1] else None   # beyond d0.40: dominance only
                        ds.append(None if x is None else tl - x)
                    else:
                        P = pts(yl, r); x = interp([p[1] for p in P], [p[0] for p in P], tl)
                        if x is None and tl > max(p[1] for p in P):
                            y1 = max(P, key=lambda p: p[1]); x = y1[0] if tv >= y1[0] else None
                        ds.append(None if x is None else tv - x)
                v = verdict(ds); summ[(kind.split(" (")[0], pn)][(T, bs)] = (v, med(js))
                print(f"  {l:24s} [{kind}] T_v {med([TV[(r, l)] for r in reps]):.3f} T_l {med([TL[(r, l)] for r in reps]):.3f} "
                      f"d_vs_ref per rep {[None if x is None else round(x, 3) for x in ds]} -> {v}; J-J0 {med(js):+.3f}")
print("\n## pre-registered serving gate (section 5.5)")
for (kind, pn), cells in summ.items():
    nb = sum(v == "better" for v, _ in cells.values()); nw = sum(v == "worse" for v, _ in cells.values()); nj = sum(j > 0.02 for _, j in cells.values())
    if kind.startswith("decode"): ok = nb >= 3 and nw == 0 and nj >= 3
    else: ok = nb >= 3 and nw == 0
    print(f"{kind:30s} {pn:5s}: better {nb}/4, worse {nw}/4, J>J0+0.02 {nj}/4 -> {'JUSTIFIES serving' if ok else 'no serving'}")
