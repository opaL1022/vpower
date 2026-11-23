#!/usr/bin/env python3
"""pdcumask.py -- analyse cumask.sh runs: decode-server token gaps split by whether the prefill server had a request
in flight ("P busy") or not ("P idle"), using wall-clock alignment of the two pdbench files (header wall_start).
usage: pdcumask.py cm_<tag>_r<k>  [...]   (prefix; reads <prefix>_D.jsonl and <prefix>_P.jsonl)
"""
import json, sys

def pct(v, p):
    if not v:
        return float("nan")
    v = sorted(v); k = (len(v) - 1) * p; f = int(k); c = min(f + 1, len(v) - 1)
    return v[f] + (v[c] - v[f]) * (k - f)

def load(fn):
    hdr, recs = None, []
    for l in open(fn):
        d = json.loads(l)
        if d.get("header"): hdr = d
        elif "i" in d: recs.append(d)
    return hdr, recs

for pre in sys.argv[1:]:
    hD, D = load(pre + "_D.jsonl"); hP, P = load(pre + "_P.jsonl")
    off = hP["wall_start"] - hD["wall_start"]          # P time + off = D time
    busy = sorted((r["send"] + off, r["done"] + off) for r in P if not r["err"])
    p_ttft = [r["chunks"][0][0] - r["send"] for r in P if r["chunks"]]
    def is_busy(t0, t1):
        return any(b0 < t1 and t0 < b1 for b0, b1 in busy)
    t_first = max(r["chunks"][0][0] for r in D)         # all 8 decodes started
    t_last = min(r["chunks"][-1][0] for r in D)         # before the first one finishes
    idle, bz = [], []
    for r in D:
        ts = [c[0] for c in r["chunks"]]
        for x, y in zip(ts, ts[1:]):
            if x < t_first or y > t_last:
                continue
            (bz if is_busy(x, y) else idle).append((y - x) * 1e3)
    span_busy = sum(min(b1, t_last) - max(b0, t_first) for b0, b1 in busy if b1 > t_first and b0 < t_last)
    print(f"{pre.split('/')[-1]:22s} D gaps idle n={len(idle):5d} p50/p90/p99={pct(idle,.5):6.2f}/{pct(idle,.9):6.2f}/{pct(idle,.99):6.2f} ms | "
          f"P-busy n={len(bz):5d} p50/p90/p99={pct(bz,.5):6.2f}/{pct(bz,.9):6.2f}/{pct(bz,.99):6.2f} ms | "
          f"P TTFT(2048) mean {sum(p_ttft)/max(len(p_ttft),1)*1e3:6.0f} ms -> {2048/(sum(p_ttft)/max(len(p_ttft),1)):6.0f} tok/s "
          f"(n={len(p_ttft)}, busy {span_busy:.1f}s in window)")
