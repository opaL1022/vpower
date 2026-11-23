#!/usr/bin/env python3
"""PREREG2 calibration: sensitivity S and pressure P from solo + synthetic-neighbour cells only (data/diag/e4). Writes calib2.json."""
import json, statistics as st, sys
from cellstats import load, group
FS = (1200, 2900); DS = (0.25, 0.5, 1)
g = group(load("data/diag/e4"))
def per(n, i=0):
    """median loop period, ms"""
    return st.median(1000 / c["tenants"][i]["its"] for c in g[n])
def spread(n, i=0):
    x = [c["tenants"][i]["its"] for c in g[n]]; return (max(x) - min(x)) / st.median(x) * 100
def interp(curve, p):
    """piecewise-linear on P; beyond the last point extend the last segment"""
    for (p0, s0), (p1, s1) in zip(curve, curve[1:]):
        if p <= p1: return s0 + (s1 - s0) * (p - p0) / (p1 - p0)
    (p0, s0), (p1, s1) = curve[-2], curve[-1]
    return s1 + (s1 - s0) * (p - p1) / (p1 - p0)
def invert(curve, s):
    """smallest P with S(P)=s on the running-max curve; s below the curve start means no pressure"""
    if s <= curve[0][1]: return 0.0
    m = [curve[0]]
    for q in curve[1:]:
        if q[1] > m[-1][1]: m.append(q)
    if len(m) < 2: return curve[-1][0]
    for (p0, s0), (p1, s1) in zip(m, m[1:]):
        if s <= s1: return p0 + (p1 - p0) * (s - s0) / (s1 - s0)
    (p0, s0), (p1, s1) = m[-2], m[-1]
    return p1 + (p1 - p0) * (s - s1) / (s1 - s0)
out = dict(S={}, P={}, solo={}, spread={})
for v in ("ffma", "triad", "gemm", "g2k", "t8", "t32"):
    for f in FS:
        t0 = per(f"{v}_s_{f}")
        out["solo"][f"{v}_{f}"] = t0
        out["S"][f"{v}_{f}"] = [[0.0, 1.0]] + [[d, per(f"{v}_b{d}_{f}") / t0] for d in DS]
        out["spread"][f"{v}_{f}"] = max(spread(f"{v}_{x}_{f}") for x in ("s", "b0.25", "b0.5", "b1"))
for k in ("ffma", "triad", "gemm", "g2k"):
    for f in FS:
        ps = []
        for pr in ("t8", "t32"):
            s = per(f"{pr}_on_{k}_{f}") / out["solo"][f"{pr}_{f}"]
            ps.append(invert(out["S"][f"{pr}_{f}"], s)); out.setdefault("probe_slow", {})[f"{pr}_on_{k}_{f}"] = round(s, 3)
        out["P"][f"{k}_{f}"] = st.mean(ps); out.setdefault("P_each", {})[f"{k}_{f}"] = ps
# g2k solo curve and power, from its two solo clocks only
cal = json.load(open("calib.json"))
t12, t29 = out["solo"]["g2k_1200"], out["solo"]["g2k_2900"]
a = (t12 - t29) / (1 / 1200 - 1 / 2900); b = t29 - a / 2900
from model import VF
vf = VF(cal["vmin"], cal["f_knee"]); rows = []
for f in FS:
    w = st.median(c["ppt_w"] - c["cores_w"] for c in g[f"g2k_s_{f}"])
    rows.append((w - cal["a0"] - cal["h0"] - cal["f_w"] * vf.phi(f)) / vf.phi(f))
out["g2k"] = dict(name="gemm", cu=20, a=a, b=b, mb=0.0, c=st.mean(rows), c_each=rows,
                  host_w=st.median(c["cores_w"] for f in FS for c in g[f"g2k_s_{f}"]))
json.dump(out, open("calib2.json", "w"), indent=1)
if __name__ == "__main__":
    for k, v in out["S"].items(): print(k, "solo ms %.3f" % out["solo"][k], "S", [round(x[1], 3) for x in v], "spread%% %.1f" % out["spread"][k])
    print("P", {k: round(v, 3) for k, v in out["P"].items()}); print("each", {k: [round(x, 2) for x in v] for k, v in out["P_each"].items()})
    print("probe", out["probe_slow"]); print("g2k", out["g2k"])
