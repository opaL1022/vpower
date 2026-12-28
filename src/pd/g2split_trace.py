"""g2split_trace.py -- node-level nsys trace of 4 arms (0.12 s each, tracing overhead included): queue gap and duration per decode op. usage: python3 g2split_trace.py trace.sqlite"""
import collections, sqlite3, statistics as st, sys
c = sqlite3.connect(sys.argv[1]); q = lambda s: c.execute(s).fetchall(); N = dict(q("select id, value from StringIds"))
tabs = [r[0] for r in q("select name from sqlite_master where type='table'")]; print("tables", [t for t in tabs if "KERNEL" in t or "MEMCPY" in t or "NVTX" in t])
K = [(s, e, sid, N.get(n, "?")[:44], g * h * i) for s, e, sid, n, g, h, i in q("select start, end, streamId, shortName, gridX, gridY, gridZ from CUPTI_ACTIVITY_KIND_KERNEL")]
M = [(s, e, sid, f"MEMCPY kind{k} {b}B", 0) for s, e, sid, k, b in q("select start, end, streamId, copyKind, bytes from CUPTI_ACTIVITY_KIND_MEMCPY")] if "CUPTI_ACTIVITY_KIND_MEMCPY" in tabs else []
cols = [r[1] for r in q("pragma table_info(NVTX_EVENTS)")]; R = sorted((s, e, t or N.get(i, "")) for s, e, t, i in q("select start, end, text, textId from NVTX_EVENTS where end is not null") if (t or N.get(i, "")).startswith("arm/"))
for s0, e0, nm in R:
    X = sorted(x for x in K + M if s0 <= x[0] and x[1] <= e0); by = collections.defaultdict(list)
    for x in X: by[x[2]].append(x)
    print(f"\n{nm}: {len(X)} ops, streams", {k: len(v) for k, v in by.items()})
    for sid, v in by.items():
        big = {x[3] for x in v if x[3].startswith("MEMCPY")}; o = collections.defaultdict(list)
        for a, b in zip(v, v[1:]): o[b[3], b[4]].append(((b[0] - a[1]) / 1e3, (b[1] - b[0]) / 1e3, a[3][:18]))
        print(f"  stream {sid}")
        for (n, gr), z in sorted(o.items(), key=lambda t: -sum(x[0] + x[1] for x in t[1]))[:12]:
            g = sorted(x[0] for x in z); d = sorted(x[1] for x in z)
            print(f"    {n:44s} grid {gr:6d} n {len(z):5d} gap us mean {st.mean(g):7.1f} p90 {g[int(.9 * len(g))]:7.1f} | dur mean {st.mean(d):7.1f} p50 {st.median(d):7.1f} p90 {d[int(.9 * len(d))]:7.1f}")
