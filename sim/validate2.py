#!/usr/bin/env python3
"""PREREG2 gate on data/diag/v2 (new data only). Writes validate2.json."""
import json, re, statistics as st
from dataclasses import replace
from cellstats import load as load_cells, group
from model import simulate, Tenant, FMAX
from model2 import load, simulate2
hw, ks, I = load()
def spec(t):
    m = re.match(r"(\w+?)gap([\d.]+)$", t); return (m.group(1), float(m.group(2))) if m else (t, 1.0)
def predict(name):
    toks, f = name.rsplit("_", 1); f = int(f); a, b = [spec(x) for x in toks.split("+")]
    n = (a[0], b[0]); d = (a[1], b[1])
    r2, p2, h2 = simulate2(n, (f, f), d, hw, ks, I)
    ts = [Tenant(ks[n[i]], f, d[i]) for i in range(2)]
    v1 = simulate(ts, hw)
    sol = [simulate([t], replace(hw, cap_gbs=1e9)) for t in ts]
    b0p = sum(s.total_w for s in sol) - (hw.a0 + hw.h0 + hw.f_w * hw.vf.phi(f))
    return f, n, d, dict(v2=r2, v1=v1.rate, b0=[s.rate[0] for s in sol]), dict(v2=p2 + h2, v1=v1.total_w, b0=b0p)
g = group(load_cells("data/diag/v2")); rows, P = [], []
print("cell | tenant | real (spread%) v2 v1 b0 || W real(sp) v2 v1 b0")
for name, cs in sorted(g.items()):
    f, n, d, R, W = predict(name)
    real_w = st.median(c["ppt_w"] for c in cs); sp_w = max(c["ppt_w"] for c in cs) - min(c["ppt_w"] for c in cs)
    P.append(dict(name=name, real=real_w, **W))
    for i in range(2):
        x = [c["tenants"][i]["its"] for c in cs]; real = st.median(x); sp = (max(x) - min(x)) / real * 100
        rows.append(dict(name=name, i=i, k=n[i], d=d[i], f=f, gapcell="gap" in name, real=real, sp=sp, v2=R["v2"][i], v1=R["v1"][i], b0=R["b0"][i]))
        print(f"{name:26s} {i} {n[i]:6s} {real:9.1f} ({sp:4.1f}%) {R['v2'][i]:9.1f} {R['v1'][i]:9.1f} {R['b0'][i]:9.1f}" + (f" || {real_w:5.1f} ({sp_w:.1f}) {W['v2']:5.1f} {W['v1']:5.1f} {W['b0']:5.1f}" if i == 0 else ""))
def e(r, k): return abs(r["real"] / r[k] - 1)
res = {}
res["G1_time_mape"] = {k: 100 * st.mean(e(r, k) for r in rows) for k in ("v2", "v1", "b0")}
res["G1_time_max"] = {k: 100 * max(e(r, k) for r in rows) for k in ("v2", "v1", "b0")}
res["G2_power_mape"] = {k: 100 * st.mean(abs(p[k] / p["real"] - 1) for p in P) for k in ("v2", "v1", "b0")}
res["G2_power_max"] = 100 * max(abs(p["v2"] / p["real"] - 1) for p in P)
bad, tot, wrong = 0, 0, []
for r in rows:
    if r["gapcell"]: pass
    sr, sm = r["b0"] / r["real"] - 1, r["b0"] / r["v2"] - 1
    if sr > 0.10: ok = sm > 0
    elif sr < 0.03: ok = sm < 0.15
    else: continue
    tot += 1
    if not ok: bad += 1; wrong.append((r["name"], r["k"], round(sr, 3), round(sm, 3)))
res["G3_direction"] = dict(checked=tot, wrong=bad, frac=bad / max(1, tot), cells=wrong)
tr = []
for r in rows:
    if r["f"] != 1200: continue
    o = [x for x in rows if x["name"] == r["name"].replace("_1200", "_2900") and x["i"] == r["i"]]
    if o: tr.append((abs((o[0]["real"] / r["real"]) / (o[0]["v2"] / r["v2"]) - 1), r["name"], r["k"]))
res["G3_trend"] = dict(n=len(tr), over25=[(round(a, 3), b, c) for a, b, c in tr if a > 0.25], max=max(a for a, _, _ in tr), mean=st.mean(a for a, _, _ in tr))
res["G4_gap"] = dict(time_err_max=100 * max(e(r, "v2") for r in rows if r["gapcell"]), time_mape=100 * st.mean(e(r, "v2") for r in rows if r["gapcell"]),
                     time_over25=[(r["name"], r["k"], round(100 * e(r, "v2"), 1)) for r in rows if r["gapcell"] and e(r, "v2") > 0.25],
                     power=[(p["name"], round(100 * (p["v2"] / p["real"] - 1), 1)) for p in P if "gap" in p["name"]])
res["named"] = [(r["name"], r["k"], round(r["real"], 1), round(r["v2"], 1), round(100 * e(r, "v2"), 1)) for r in rows
                if any(r["name"] == f"{x}_{f}" for x in ("gemm+gemm", "triad+gemm") for f in (1200, 2900)) or "g2k" in r["name"]]
res["spread_its_median_pct"] = st.median(r["sp"] for r in rows); res["spread_its_max_pct"] = max(r["sp"] for r in rows)
print(json.dumps(res, indent=1)); json.dump(res, open("validate2.json", "w"), indent=1)
