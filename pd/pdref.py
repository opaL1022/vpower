#!/usr/bin/env python3
"""pdref.py -- upper-reference analysis (descriptive).
  decode-alone (burst runs: C requests sent at t=0): token gaps inside the window where ALL C requests are decoding
      (after the last first-token, before the first last-token) -> no prefill is running in that window.
      Reports C, L_in, ITL p50/p90/p99, decode tok/s in the window.
  prefill-alone (closed-loop runs with n_predict=1): TTFT p50 and prefill tok/s = L_in / TTFT (conc 1) or
      sum(L_in) / span (conc > 1).
usage: pdref.py decode FILE...   |   pdref.py prefill FILE...   |   pdref.py conc FILE...
"""
import json, sys

def pct(v, p):
    if not v: return float("nan")
    v = sorted(v); k = (len(v) - 1) * p; f = int(k); c = min(f + 1, len(v) - 1)
    return v[f] + (v[c] - v[f]) * (k - f)

def load(fn):
    hdr, recs = None, []
    for l in open(fn):
        d = json.loads(l)
        if d.get("header"): hdr = d
        elif "i" in d: recs.append(d)
    return hdr, recs

mode, files = sys.argv[1], sys.argv[2:]
if mode == "conc":
    # time-averaged number of requests in decode (first token .. done) and waiting/prefilling (arrival .. first token)
    # over the scoring window (requests 10%..90% by arrival), for matching decode-alone references to a load point
    for fn in files:
        hdr, R = load(fn)
        R = sorted([r for r in R if not r["err"] and r["chunks"]], key=lambda r: r["arrival"])
        k = len(R) // 10; W = R[k:len(R) - k]
        t0 = W[0]["arrival"]; t1 = W[-1]["arrival"]
        dec = sum(max(0, min(r["done"], t1) - max(r["chunks"][0][0], t0)) for r in R) / (t1 - t0)
        pre = sum(max(0, min(r["chunks"][0][0], t1) - max(r["arrival"], t0)) for r in R) / (t1 - t0)
        print(f"{fn.split('/')[-1]:44s} rate={hdr['args']['rate']} mean in-decode={dec:5.2f} mean waiting/prefill={pre:5.2f}")
    sys.exit(0)
for fn in files:
    hdr, R = load(fn)
    R = [r for r in R if not r["err"] and r["chunks"]]
    if mode == "decode":
        t0 = max(r["chunks"][0][0] for r in R); t1 = min(r["chunks"][-1][0] for r in R)
        g = []; ntok = 0
        for r in R:
            ts = [c[0] for c in r["chunks"] if t0 <= c[0] <= t1]
            g += [(b - a) * 1e3 for a, b in zip(ts, ts[1:])]; ntok += max(len(ts) - 1, 0)
        print(f"{fn.split('/')[-1]:44s} C={len(R):3d} L_in={R[0]['L_in']:5d} window {t1-t0:6.1f}s ITL p50/p90/p99="
              f"{pct(g,.5):6.2f}/{pct(g,.9):6.2f}/{pct(g,.99):6.2f} ms  decode {ntok/(t1-t0) if t1>t0 else float('nan'):7.1f} tok/s")
    else:
        tt = [r["chunks"][0][0] - r["send"] for r in R]
        span = max(r["done"] for r in R) - min(r["send"] for r in R)
        conc = hdr["args"]["conc"]
        print(f"{fn.split('/')[-1]:44s} conc={conc} L_in={R[0]['L_in']:5d} n={len(R)} TTFT p50/p90={pct(tt,.5)*1e3:7.1f}/{pct(tt,.9)*1e3:7.1f} ms "
              f"prefill {sum(r['L_in'] for r in R)/span:7.0f} tok/s (span)  {R[0]['L_in']/pct(tt,.5):7.0f} tok/s (L/TTFT50)")
