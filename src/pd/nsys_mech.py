"""nsys_mech.py -- interference mechanism from nsys windows (CUPTI kernel activity = concurrent, not serialized; PM
sampling = GPU-wide metrics at 10 kHz). Runs on the node (python sqlite3 only).
usage: python3 nsys_mech.py <window>.sqlite [...]
Per window:
  1. kernels grouped by (stream, short name, grid size): count, total / mean / median duration (us).
     The prefill stream is identified as the stream carrying the largest-grid fused_moe kernels.
  2. GPU metrics (gh100-ct set): mean of every metric over the window, and conditional means over the samples taken
     while a prefill-stream kernel was running vs while none was (decode only / idle), so e.g. SMs-active, warp
     occupancy, DRAM bandwidth and L2 traffic can be read for 'prefill running' with and without decode."""
import sqlite3, sys, bisect, statistics as st, collections

def q(c, s):
    try:
        return c.execute(s).fetchall()
    except Exception as e:
        print("   sql error:", e); return []

for f in sys.argv[1:]:
    c = sqlite3.connect(f)
    names = dict(q(c, "select id, value from StringIds"))
    K = q(c, "select start, end, streamId, shortName, gridX*gridY*gridZ, blockX*blockY*blockZ from CUPTI_ACTIVITY_KIND_KERNEL")
    print(f"== {f}: {len(K)} kernels")
    if not K:
        continue
    t0 = min(k[0] for k in K); t1 = max(k[1] for k in K)
    agg = collections.defaultdict(list)
    for s, e, sid, sn, g, b in K:
        agg[(sid, names.get(sn, str(sn))[:60], g, b)].append((e - s) / 1e3)
    moe = [(max(g for (sid2, n, g, b) in agg if sid2 == sid and "fused_moe" in n), sid) for sid in set(k[2] for k in K)
           if any("fused_moe" in n for (sid2, n, g, b) in agg if sid2 == sid)]
    pstream = max(moe)[1] if moe else None
    per_stream = collections.Counter()
    for (sid, n, g, b), v in agg.items():
        per_stream[sid] += sum(v)
    print(f"   window {(t1 - t0) / 1e9:.2f} s; busy us per stream: " + ", ".join(f"{sid}:{t/1e3:.0f}ms" for sid, t in per_stream.most_common(6)) + f"; prefill stream {pstream}")
    print("   | stream | kernel | grid | block | n | mean us | p50 us | total ms |")
    print("   |--|--|--:|--:|--:|--:|--:|--:|")
    top = sorted(agg.items(), key=lambda kv: -sum(kv[1]))[:24]
    for (sid, n, g, b), v in top:
        print(f"   | {sid}{'*' if sid == pstream else ''} | {n} | {g} | {b} | {len(v)} | {st.mean(v):.1f} | {st.median(v):.1f} | {sum(v)/1e3:.1f} |")
    # GPU metrics
    M = dict((r[0], r[1]) for r in q(c, "select distinct metricId, metricName from TARGET_INFO_GPU_METRICS"))
    if not M:
        print("   no GPU metrics in this window"); continue
    P = sorted((s, e) for s, e, sid, *_ in K if sid == pstream)
    ps = [p[0] for p in P]
    def pre_active(t):
        i = bisect.bisect_right(ps, t) - 1
        return i >= 0 and P[i][1] >= t
    others = sorted((s, e) for s, e, sid, *_ in K if sid != pstream)
    os_ = [p[0] for p in others]
    def other_active(t):
        i = bisect.bisect_right(os_, t) - 1
        return i >= 0 and others[i][1] >= t
    rows = q(c, "select timestamp, metricId, value from GPU_METRICS")
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    for t, mid, v in rows:
        a = pre_active(t); o = other_active(t)
        key = "pre+other" if a and o else "pre only" if a else "other only" if o else "idle"
        by[M.get(mid, str(mid))][key].append(v)
    print("   | metric | pre+other | pre only | other only | idle |")
    print("   |--|--:|--:|--:|--:|")
    for m in sorted(by):
        d = by[m]
        print(f"   | {m} | " + " | ".join(f"{st.mean(d[k]):.1f} (n={len(d[k])})" if d[k] else "—" for k in ("pre+other", "pre only", "other only", "idle")) + " |")
