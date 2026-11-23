#!/usr/bin/env python3
"""PREREG3 gate on data/diag/v3 (new data only). Writes validate3.json."""
import json, re, statistics as st
from dataclasses import replace
from cellstats import load as load_cells, group
from model import simulate, Tenant
from model2 import load, simulate2
from model3 import simulate3
hw, ks, I = load()
def parse(name):
    toks, f = name.rsplit("_", 1); n, g = [], []
    for t in toks.split("+"):
        a, b = t.split("@"); n.append(a); g.append(int(b) / 1000)
    return int(f), n, g
def nominal(n, f, g): return ks[n].t(f) / (ks[n].t(f) + g)
rows, P = [], []
print("cell | tenant | real (sp%) v3 v2 b0 || W real(sp) v3 v2 b0")
for name, cs in sorted(group(load_cells("data/diag/v3")).items()):
    f, n, g = parse(name); fs = [f] * len(n)
    r3, p3, h3, _, _ = simulate3(n, fs, g, hw, ks, I)
    d = [nominal(a, f, b) for a, b in zip(n, g)]
    sol = [simulate([Tenant(ks[a], f, x)], replace(hw, cap_gbs=1e9)) for a, x in zip(n, d)]
    if len(n) == 2:
        r2, p2, h2 = simulate2(tuple(n), (f, f), tuple(d), hw, ks, I)
    else:
        r2, p2, h2 = sol[0].rate, sol[0].power, sol[0].host
    b0p = sum(s.total_w for s in sol) - (len(n) - 1) * (hw.a0 + hw.h0 + hw.f_w * hw.vf.phi(f))
    solo3 = [simulate3([a], [f], [b], hw, ks, I)[0][0] for a, b in zip(n, g)]
    real_w = st.median(c["ppt_w"] for c in cs); sp_w = max(c["ppt_w"] for c in cs) - min(c["ppt_w"] for c in cs)
    P.append(dict(name=name, real=real_w, v3=p3 + h3, v2=p2 + h2, b0=b0p))
    for i in range(len(n)):
        x = [c["tenants"][i]["its"] for c in cs]; real = st.median(x)
        rows.append(dict(name=name, k=n[i], f=f, real=real, sp=(max(x) - min(x)) / real * 100, v3=r3[i], v2=r2[i], b0=sol[i].rate[0], solo=solo3[i]))
        print(f"{name:26s} {i} {n[i]:6s} {real:9.1f} ({rows[-1]['sp']:4.1f}%) {r3[i]:9.1f} {r2[i]:9.1f} {sol[i].rate[0]:9.1f}" + (f" || {real_w:5.1f} ({sp_w:.1f}) {p3+h3:5.1f} {p2+h2:5.1f} {b0p:5.1f}" if i == 0 else ""))
e = lambda r, k: abs(r["real"] / r[k] - 1)
res = dict(G1_time_mape={k: 100 * st.mean(e(r, k) for r in rows) for k in ("v3", "v2", "b0")},
           G2_power_mape={k: 100 * st.mean(abs(p[k] / p["real"] - 1) for p in P) for k in ("v3", "v2", "b0")})
bad, tot, wrong = 0, 0, []
for r in rows:
    sr, sm = r["solo"] / r["real"] - 1, r["solo"] / r["v3"] - 1
    if sr > 0.10: ok = sm > 0
    elif sr < 0.03: ok = sm < 0.15
    else: continue
    tot += 1
    if not ok: bad += 1; wrong.append((r["name"], r["k"], round(sr, 3), round(sm, 3)))
res["G3_direction"] = dict(checked=tot, wrong=bad, frac=bad / max(1, tot), cells=wrong)
res["G4_time_over25"] = [(r["name"], r["k"], round(r["real"], 1), round(r["v3"], 1), round(100 * e(r, "v3"), 1)) for r in rows if e(r, "v3") > 0.25]
res["G4_power_over15"] = [(p["name"], round(p["real"], 1), round(p["v3"], 1), round(100 * (p["v3"] / p["real"] - 1), 1)) for p in P if abs(p["v3"] / p["real"] - 1) > 0.15]
res["n_tenants"] = len(rows); res["n_cells"] = len(P)
res["time_max"] = 100 * max(e(r, "v3") for r in rows); res["power_max"] = 100 * max(abs(p["v3"] / p["real"] - 1) for p in P)
res["spread_median_pct"] = st.median(r["sp"] for r in rows); res["spread_max_pct"] = max(r["sp"] for r in rows)
res["PASS"] = (res["G1_time_mape"]["v3"] <= 25 and res["G1_time_mape"]["v3"] < min(res["G1_time_mape"]["v2"], res["G1_time_mape"]["b0"])
               and res["G2_power_mape"]["v3"] <= 15 and res["G2_power_mape"]["v3"] < min(res["G2_power_mape"]["v2"], res["G2_power_mape"]["b0"])
               and res["G3_direction"]["frac"] <= 0.10 and not res["G4_time_over25"] and not res["G4_power_over15"])
print(json.dumps(res, indent=1)); json.dump(res, open("validate3.json", "w"), indent=1)
