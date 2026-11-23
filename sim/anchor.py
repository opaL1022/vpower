#!/usr/bin/env python3
"""Measured anchor vs model: whole-GPU DVFS against idle insertion at the same budget, same pair. Writes anchor.json.
The model's numbers are exploratory: v3 did not pass the per-cell gate."""
import json, statistics as st
from cellstats import load as load_cells
from model2 import load
from model3 import simulate3
PAIRS = ["ffma+triad", "ffma+gemm", "triad+gemm", "gemm+gemm", "triad+triad", "ffma+ffma"]
FS = (1000, 1400, 1800, 2300, 2600, 2900); DS = (0.85, 0.7, 0.5, 0.3); BUD = (0.9, 0.75, 0.6, 0.45)
hw, ks, I = load()
cells = load_cells("data/diag/a1")
def best_at(curve, b):
    """Highest score reachable at power <= b, linear between measured points; None if b is below every point."""
    pts = sorted(curve); best = None
    for (p0, s0), (p1, s1) in zip(pts, pts[1:]):
        if p1 <= b: best = max(best or 0, s1)
        elif p0 <= b: best = max(best or 0, s0 + (s1 - s0) * (b - p0) / (p1 - p0))
    if pts[0][0] <= b: best = max(best or 0, pts[0][1])
    return best
def gm(x): return (x[0] * x[1]) ** 0.5
def real_curves(pair, rep, key):
    ref = cells[f"{pair}_dvfs2900_r{rep}"]; rr = [t["its"] for t in ref["tenants"]]
    def pt(c):
        return (key(c), gm([t["its"] / x for t, x in zip(c["tenants"], rr)]))
    return key(ref), [pt(cells[f"{pair}_dvfs{f}_r{rep}"]) for f in FS], [pt(cells[f"{pair}_dvfs2900_r{rep}"])] + [pt(cells[f"{pair}_idle{d}_r{rep}"]) for d in DS]
def model_curves(pair):
    n = pair.split("+"); r0, p0, *_ = simulate3(n, [2900, 2900], [0, 0], hw, ks, I)
    def pt(fs, g):
        r, p, *_ = simulate3(n, fs, g, hw, ks, I); return (p, gm([a / b for a, b in zip(r, r0)]))
    dv = [pt([f, f], [0, 0]) for f in FS]
    idl = [pt([2900, 2900], [0, 0])] + [pt([2900, 2900], [ks[k].t(2900) * (1 / d - 1) for k in n]) for d in DS]
    return p0, dv, idl
KEYS = {"ppt_minus_cores": lambda c: c["ppt_w"] - c["cores_w"], "ppt": lambda c: c["ppt_w"]}
out = []
for pair in PAIRS:
    mp, mdv, mid = model_curves(pair)
    for fr in BUD:
        row = dict(pair=pair, frac=fr)
        for kn, key in KEYS.items():
            gains, dvs, ids = [], [], []
            for rep in (1, 2, 3):
                r0, dv, idl = real_curves(pair, rep, key)
                a, b = best_at(dv, fr * r0), best_at(idl, fr * r0)
                dvs.append(a); ids.append(b)
                if a and b: gains.append(100 * (a / b - 1))
            row[kn] = dict(gain=round(st.median(gains), 1) if gains else None, lo=round(min(gains), 1) if gains else None, hi=round(max(gains), 1) if gains else None,
                           n=len(gains), dvfs=[None if x is None else round(x, 3) for x in dvs], idle=[None if x is None else round(x, 3) for x in ids])
        a, b = best_at(mdv, fr * mp), best_at(mid, fr * mp)
        row["model"] = dict(gain=round(100 * (a / b - 1), 1) if a and b else None, dvfs=a and round(a, 3), idle=b and round(b, 3))
        out.append(row)
chk, wrong, per = 0, 0, {}
for r in out:
    g = r["ppt_minus_cores"]; m = r["model"]["gain"]
    sp = None if g["gain"] is None else max(g["hi"] - g["lo"], 1.0)
    r["counted"] = bool(g["gain"] is not None and m is not None and abs(g["gain"]) > sp)
    if r["counted"]:
        chk += 1
        r["opposite"] = (g["gain"] > 0) != (m > 0)
        if r["opposite"]: wrong += 1; per[r["pair"]] = per.get(r["pair"], 0) + 1
    r["diff_model_minus_real"] = None if g["gain"] is None or m is None else round(m - g["gain"], 1)
res = dict(rows=out, counted=chk, opposite=wrong, opposite_by_pair=per, stop=(chk > 0 and wrong / chk > 0.10) or any(v >= 2 for v in per.values()))
json.dump(res, open("anchor.json", "w"), indent=1)
print("pair frac | real gain% PPT-cores [lo,hi] n | real gain% PPT | model gain% | model-real | counted opposite")
for r in out:
    g, h, m = r["ppt_minus_cores"], r["ppt"], r["model"]
    print(f"{r['pair']:12s} {r['frac']:.2f} | {g['gain']} [{g['lo']},{g['hi']}] n={g['n']} dv={g['dvfs']} id={g['idle']} | ppt {h['gain']} | model {m['gain']} (dv {m['dvfs']} id {m['idle']}) | diff {r['diff_model_minus_real']} | {r['counted']} {r.get('opposite','')}")
print({k: res[k] for k in ("counted", "opposite", "opposite_by_pair", "stop")})
