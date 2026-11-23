#!/usr/bin/env python3
"""pdoverlap.py -- from a rocprofv3 kernel trace CSV, measure GPU-time overlap of kernels issued by different host
threads (= different llama_contexts / HIP streams in dualctx).  Prints per-thread busy time (union of kernel
intervals) and the pairwise intersection, overall and in 1-s bins (bins with both threads busy = concurrent phases).
usage: pdoverlap.py trace_kernel_trace.csv"""
import csv, sys
from collections import defaultdict
iv = defaultdict(list)
for r in csv.DictReader(open(sys.argv[1])):
    iv[(r["Thread_Id"], r["Queue_Id"])].append((int(r["Start_Timestamp"]), int(r["End_Timestamp"])))
def union(xs):
    xs.sort(); out = []
    for s, e in xs:
        if out and s <= out[-1][1]: out[-1][1] = max(out[-1][1], e)
        else: out.append([s, e])
    return out
U = {k: union(v) for k, v in iv.items() if len(v) > 1000}
t0 = min(u[0][0] for u in U.values())
keys = sorted(U, key=lambda k: -len(iv[k]))[:2]
def inter(a, b):
    i = j = 0; tot = 0; segs = []
    while i < len(a) and j < len(b):
        s = max(a[i][0], b[j][0]); e = min(a[i][1], b[j][1])
        if s < e: tot += e - s; segs.append((s, e))
        if a[i][1] < b[j][1]: i += 1
        else: j += 1
    return tot, segs
for k in U:
    print(f"thread/queue {k}: kernels {len(iv[k])}, busy {sum(e-s for s,e in U[k])/1e9:.3f} s")
ks = sorted(U)
for x in range(len(ks)):
    for y in range(x + 1, len(ks)):
        if ks[x][1] == ks[y][1]:
            continue
        tot, _ = inter(U[ks[x]], U[ks[y]])
        if tot > 1e7:
            bx = sum(e - s for s, e in U[ks[x]]); by = sum(e - s for s, e in U[ks[y]])
            # active window of the pair = overlap of their [first,last] spans
            w0 = max(U[ks[x]][0][0], U[ks[y]][0][0]); w1 = min(U[ks[x]][-1][1], U[ks[y]][-1][1])
            print(f"{ks[x]} x {ks[y]}: both-busy {tot/1e9:.3f} s; common span {(w1-w0)/1e9:.3f} s; "
                  f"busy in span: {sum(min(e,w1)-max(s,w0) for s,e in U[ks[x]] if e>w0 and s<w1)/1e9:.3f} / "
                  f"{sum(min(e,w1)-max(s,w0) for s,e in U[ks[y]] if e>w0 and s<w1)/1e9:.3f} s")
