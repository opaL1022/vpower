#!/usr/bin/env python3
"""Per-arm table: tenant it/s median [min-max], event p50, wall-busy (its*p50), PPT, gfx activity, DRAM counters."""
import sys, csv, collections, statistics as st
sys.path.insert(0, "."); sys.path.insert(0, "..")
from cellstats import load, group
d = sys.argv[1]
for name, cs in sorted(group(load(d)).items()):
    n = len(cs[0]["tenants"]); parts = []
    for i in range(n):
        its = sorted(c["tenants"][i]["its"] for c in cs if len(c["tenants"]) > i); p = st.median(c["tenants"][i]["p50"] for c in cs if len(c["tenants"]) > i)
        parts.append(f"{cs[0]['tenants'][i]['kind'][:1]} {st.median(its):8.1f} [{its[0]:.1f}-{its[-1]:.1f}] p50 {p:7.3f} busy {st.median(its)*p/1000:.2f}")
    print(f"{name:16s} n={len(cs)} W={st.median(c['ppt_w'] for c in cs):5.1f} act={st.median(c['gfx_act'] for c in cs):3.0f} r={cs[0]['dram_r']:6.0f} w={cs[0]['dram_w']:6.0f} | "+" | ".join(parts))
