#!/usr/bin/env python3
"""Turn raw cells (results.csv + <cell>.mon) into one row per cell with steady-state sensor means.
Steady window: from t_start+5 s to t_end-0.5 s (PPT has t90 about 2.3 s). Reports first/second half PPT drift."""
import csv, os, sys, collections, statistics as st
def load(d):
    cells = collections.OrderedDict()
    for r in csv.DictReader(open(f"{d}/results.csv")):
        cells.setdefault(r["cell"], []).append(r)
    out = {}
    for id, rs in cells.items():
        path = f"{d}/{id}.mon"
        if not os.path.exists(path): continue
        t0, t1 = float(rs[0]["t_start"]), float(rs[0]["t_end"])
        m = [x for x in csv.DictReader(open(path)) if t0 + 5 < float(x["t_s"]) < t1 - 0.5]
        if len(m) < 10: continue
        mean = {k: st.mean(float(x[k]) for x in m) for k in ("ppt_w", "gfx_w", "cores_w", "sclk_mhz", "temp_c", "dram_r", "dram_w", "gfx_act")}
        h = len(m) // 2
        mean["drift"] = st.mean(float(x["ppt_w"]) for x in m[h:]) / max(1e-9, st.mean(float(x["ppt_w"]) for x in m[:h])) - 1
        mean["tenants"] = [dict(kind=r["kind"], its=float(r["its"]), p50=float(r["p50_ms"])) for r in rs if r["kind"] != "idle" and r["tag"] != "FAILED"]
        mean["mhz"] = rs[0]["mhz"]
        out[id] = mean
    return out
def group(cells):
    """cell id without _rN -> list of cells"""
    g = collections.defaultdict(list)
    for id, c in cells.items():
        g[id.rsplit("_r", 1)[0]].append(c)
    return g
if __name__ == "__main__":
    for name, cs in sorted(group(load(sys.argv[1])).items()):
        c = cs[0]
        its = "/".join(f"{st.median(x['tenants'][i]['its'] for x in cs):.1f}" for i in range(len(c["tenants"])))
        print(f"{name:26s} n={len(cs)} ppt={st.median(x['ppt_w'] for x in cs):6.1f} (sp {max(x['ppt_w'] for x in cs)-min(x['ppt_w'] for x in cs):4.1f}) gfx={st.median(x['gfx_w'] for x in cs):5.1f} cores={st.median(x['cores_w'] for x in cs):4.1f} sclk={st.median(x['sclk_mhz'] for x in cs):5.0f} T={c['temp_c']:4.0f} dr={c['drift']*100:+.1f}% r={c['dram_r']:6.0f} w={c['dram_w']:6.0f} its={its}")
