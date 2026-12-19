#!/usr/bin/env python3
"""Ablation of the concurrency terms on the PREREG3 data (AMD APU, 60 cells). Post-hoc: run after the gate, no parameter is refitted.
usage: cd sim && python3 ../src/power_model_ablation_amd.py"""
import statistics as st, sys
sys.path.insert(0, ".")
from cellstats import load as load_cells, group
from model2 import load
from model3 import solve
hw, ks, I = load()
class NoInterference:
    pressure = staticmethod(lambda k, f: 0.0)
    slowdown = staticmethod(lambda k, f, p: 1.0)
rows = []
for name, cs in sorted(group(load_cells("data/diag/v3")).items()):
    toks, f = name.rsplit("_", 1); f = int(f)
    n, g = zip(*((t.split("@")[0], int(t.split("@")[1]) / 1000) for t in toks.split("+")))
    fs = [f] * len(n)
    full = solve(n, fs, g, ks, I)[2]; noi = solve(n, fs, g, ks, NoInterference)[2]
    fixf = solve(n, [2900] * len(n), g, ks, I)[2]
    S1 = [I.slowdown(a, f, sum(I.pressure(b, f) for j, b in enumerate(n) if j != i)) for i, a in enumerate(n)]   # neighbours always busy
    nofb = [ks[a].t(f) * max(s, .05) + x for a, s, x in zip(n, S1, g)]
    for i in range(len(n)):
        real = 1000 / st.median(c["tenants"][i]["its"] for c in cs)
        rows.append((len(n), any(g), real, full[i], noi[i], nofb[i], fixf[i]))
def rep(tag, R):
    print(f"{tag:34s} n={len(R):3d} " + "  ".join(f"{k} {100*st.mean(abs(r[c]/r[2]-1) for r in R):5.1f}% (max {100*max(abs(r[c]/r[2]-1) for r in R):4.0f}%)"
          for k, c in (("full", 3), ("no interference", 4), ("neighbour always busy", 5), ("clock fixed 2900", 6))))
rep("all", rows); rep("one tenant", [r for r in rows if r[0] == 1]); rep("two or more tenants", [r for r in rows if r[0] > 1])
