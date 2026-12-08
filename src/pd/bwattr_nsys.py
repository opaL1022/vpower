"""bwattr_nsys.py -- cross-check of bwattr.py --mode xcheck under nsys (-t nvtx, --gpu-metrics-set gh100, 10 kHz; gh100-ct has no DRAM metric, smoke 991215).
GPU metrics are whole-GPU PM samples (not per stream): for every NVTX range "arm/<label>" print the mean of every metric over the
middle 80 % of the range. Units are whatever nsys reports (mostly % of peak); DRAM read / write bandwidth % x peak gives GB/s.
usage: python3 bwattr_nsys.py <file>.sqlite  (python sqlite3 only)"""
import sqlite3, sys, collections, statistics as st
c = sqlite3.connect(sys.argv[1])
def q(s):
    try: return c.execute(s).fetchall()
    except Exception as e: print("sql error:", e); return []
cols = [r[1] for r in q("pragma table_info(NVTX_EVENTS)")]
if "textId" in cols:
    names = dict(q("select id, value from StringIds"))
    R = [(s, e, t if t is not None else names.get(ti, "")) for s, e, t, ti in q("select start, end, text, textId from NVTX_EVENTS where end is not null")]
else:
    R = q("select start, end, text from NVTX_EVENTS where end is not null")
R = sorted((s, e, t) for s, e, t in R if t and t.startswith("arm/"))
M = dict(q("select distinct metricId, metricName from TARGET_INFO_GPU_METRICS"))
rows = q("select timestamp, metricId, value from GPU_METRICS order by timestamp")
print(f"{len(R)} arm ranges, {len(M)} metrics, {len(rows)} samples")
want = [m for m in sorted(set(M.values())) if any(k in m for k in ("DRAM", "SMs Active", "SM Issue", "Tensor Active", "Warps Active", "L2 Sector Hit", "to Device"))]
print("| arm | " + " | ".join(want) + " |"); print("|--|" + "--:|" * len(want))
import bisect
ts = [r[0] for r in rows]
for s, e, t in R:
    a0 = s + 0.1 * (e - s); a1 = e - 0.1 * (e - s); i0 = bisect.bisect_left(ts, a0); i1 = bisect.bisect_right(ts, a1)
    by = collections.defaultdict(list)
    for _, mid, v in rows[i0:i1]: by[M.get(mid, str(mid))].append(v)
    print(f"| {t[4:]} | " + " | ".join(f"{st.mean(by[m]):.1f}" if by[m] else "-" for m in want) + " |")
