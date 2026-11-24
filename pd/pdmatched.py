#!/usr/bin/env python3
"""pdmatched.py -- analyse matched.sh logs.  Decode steps are split by whether a prefill iteration was in flight
(prefill interval = [t_end - ms, t_end]); prefill slowdown is vs the separate prefill-alone process.
usage: pdmatched.py <tag> <reps>"""
import sys
def pct(v, p):
    if not v: return float("nan")
    v = sorted(v); k = (len(v) - 1) * p; f = int(k); c = min(f + 1, len(v) - 1); return v[f] + (v[c] - v[f]) * (k - f)
def rd(fn):
    D, P = [], []
    for l in open(fn):
        x = l.split()
        if x and x[0] == "D": D.append((float(x[1]), float(x[2])))
        if x and x[0] == "P": P.append((float(x[1]), float(x[2])))
    return D, P
tag, reps = sys.argv[1], int(sys.argv[2])
for r in range(1, reps + 1):
    _, Pa = rd(f"data/mt_{tag}_palone_r{r}.txt"); pa = pct([m for _, m in Pa], .5)
    for arr, files in (("dual-context", [f"data/mt_{tag}_ctx_r{r}.txt"]), ("dual-process", [f"data/mt_{tag}_procD_r{r}.txt", f"data/mt_{tag}_procP_r{r}.txt"])):
        D, P = [], []
        for fn in files:
            d, p = rd(fn); D += d; P += p
        iv = [(t - m / 1e3, t) for t, m in P]
        p0 = min(a for a, _ in iv); p1 = max(b for _, b in iv)
        busy = lambda t0, t1: any(a < t1 and t0 < b for a, b in iv)
        alone = [m for t, m in D if t - m / 1e3 > p1 + 0.5 or t < p0 - 0.5]
        conc = [m for t, m in D if busy(t - m / 1e3, t)]
        pc = pct([m for _, m in P], .5)
        print(f"rep{r} {arr:13s} decode step p50 alone {pct(alone,.5):6.2f} -> during prefill {pct(conc,.5):6.2f} ms (x{pct(conc,.5)/pct(alone,.5):.2f}; p99 {pct(alone,.99):6.2f} -> {pct(conc,.99):6.2f}) | "
              f"prefill {LP if False else ''}iter p50 alone {pa:7.1f} -> {pc:7.1f} ms (x{pc/pa:.2f}) | n_dec {len(alone)}/{len(conc)} n_pre {len(P)} | G={pct(alone,.5)/pct(conc,.5)+pa/pc:.2f}")
