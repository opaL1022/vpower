"""prefill_gaps.py -- prefill-stream busy vs span (inter-kernel gaps) from nsys sqlite exports.
usage: python3 prefill_gaps.py <window.sqlite> [...]
Prefill stream = stream with the largest-grid fused_moe kernel. Its kernels are grouped into prefill forwards
(a gap > 3 ms starts a new forward). Per forward: span (first start -> last end), busy (union of kernel time),
gap share = 1 - busy/span. Reports medians over forwards with span >= 20 ms."""
import sqlite3, sys, statistics as st
for f in sys.argv[1:]:
    c = sqlite3.connect(f); names = dict(c.execute("select id, value from StringIds"))
    K = c.execute("select start, end, streamId, shortName, gridX*gridY*gridZ from CUPTI_ACTIVITY_KIND_KERNEL").fetchall()
    m = max(((g, sid) for s, e, sid, sn, g in K if names.get(sn, "").startswith("fused_moe")), default=(0, None))[1]
    P = sorted((s, e) for s, e, sid, sn, g in K if sid == m)
    fw, cur = [], []
    for s, e in P:
        if cur and s - cur[-1][1] > 3e6:
            fw.append(cur); cur = []
        cur.append((s, e))
    if cur: fw.append(cur)
    rows = []
    for k in fw:
        span = k[-1][1] - k[0][0]
        if span < 20e6: continue
        busy = 0; last = 0
        for s, e in k:
            s = max(s, last)
            if e > s: busy += e - s
            last = max(last, e)
        rows.append((span / 1e6, busy / 1e6, 1 - busy / span))
    if rows:
        print(f"{f}: prefill stream {m}, forwards {len(rows)}: span p50 {st.median(r[0] for r in rows):.1f} ms, busy p50 {st.median(r[1] for r in rows):.1f} ms, gap share p50 {st.median(r[2] for r in rows):.1%}")
    else:
        print(f"{f}: no prefill forwards >= 20 ms")
