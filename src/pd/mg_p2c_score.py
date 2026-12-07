#!/usr/bin/env python3
"""mg_p2c_score.py -- score the section 38 stress test (NCCL_CGA_CLUSTER_SIZE=1) against its pre-registration.
usage: mg_p2c_score.py <arm dir mgca1_<job>> [<ar.jsonl>]
Per arm: hang (hang.smi present), per rate completed / median TPOT / P99 ITL / output tok/s, E5 (rank-0 D probe p50
with P in flight minus without), NCCL env pick-up count in the server log (C arms). Then the AR latency table.
"""
import json
import os
import statistics as st
import sys

D = sys.argv[1]
P = "pdpriogo_p256_v3_kE_kL_kI_kV4096_kO_kX4_kC"
ARMS = [f"{P}_s1"] + [f"{P}_cg1_s{k}" for k in range(1, 6)] + [f"{P}_s2"]
if os.environ.get("ARMS_FROM_LOGS") == "1":   # section 40: discover the arms from the server logs, in run order (mtime)
    import glob
    ARMS = [os.path.basename(f)[:-len(".server.log")] for f in sorted(glob.glob(os.path.join(D, "*.server.log")), key=os.path.getmtime)]


def csvrows(p):
    if not os.path.exists(p):
        return []
    L = open(p).read().strip().split("\n")
    h = L[0].split(",")
    return [dict(zip(h, x.split(","))) for x in L[1:] if x]


for a in ARMS:
    short = a[len(P):] or "_A"
    hang = any(os.path.exists(os.path.join(D, f"{a}.r{r}.hang.smi.txt")) for r in "01")
    row = [f"{short:9s} HANG={'YES' if hang else 'no '}"]
    for r in (24, 28, 32):
        f = os.path.join(D, f"{a}.r{r}.json")
        if not os.path.exists(f):
            row.append(f"r{r}: -")
            continue
        j = json.load(open(f))
        row.append(f"r{r}: n={j.get('completed')} TPOT {j.get('median_tpot_ms', 0):.2f} P99ITL {j.get('p99_itl_ms', 0):.2f} "
                   f"out {j.get('output_throughput', 0):.0f}")
    S = csvrows(os.path.join(D, f"{a}.r0.steps.csv"))
    pr0 = [float(x["gpu_ms"]) * 1e3 for x in S if x.get("kind") == "probe" and x.get("pf_inflight") == "0"]
    pr1 = [float(x["gpu_ms"]) * 1e3 for x in S if x.get("kind") == "probe" and x.get("pf_inflight") not in (None, "0")]
    if pr0 and pr1:
        row.append(f"E5 {st.median(pr0):.1f}->{st.median(pr1):.1f} us ({st.median(pr1) - st.median(pr0):+.1f}; n {len(pr0)}/{len(pr1)})")
    lg = os.path.join(D, f"{a}.server.log")
    if os.path.exists(lg):
        t = open(lg, errors="replace").read()
        row.append(f"cga_env_lines {t.count('NCCL_CGA_CLUSTER_SIZE set by environment to 1')} mismatch {t.count('RANK MISMATCH')}")
    print(" | ".join(row))

if len(sys.argv) > 2:
    R = [json.loads(l) for l in open(sys.argv[2]) if l.strip()]
    print("\nNCCL AR latency (us, median of the two runs per tag)")
    for b in sorted({x["bytes"] for x in R}):
        d = [x["us_med"] for x in R if x["bytes"] == b and x["tag"] == "def"]
        c = [x["us_med"] for x in R if x["bytes"] == b and x["tag"] == "cg1"]
        if d and c:
            md, mc = st.mean(d), st.mean(c)
            print(f"  {b:>9d} B ({b // 4096 if b >= 262144 else 0:>4d} tok): default {md:7.2f}  cluster1 {mc:7.2f}  {100 * (mc / md - 1):+.1f}%")
