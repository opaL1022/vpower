"""x3_nsgap.py -- from an nsys sqlite export: per stream (one stream = one partition's graph), consecutive-kernel
gaps (start of kernel i+1 - end of kernel i), per kernel name total time / count, and the gap share of the span.
Only the busiest stream(s) are reported; the first and last 10% of kernels are dropped (warm-up / tail)."""
import sqlite3, sys, collections
db = sqlite3.connect(sys.argv[1])
names = dict(db.execute("select id, value from StringIds"))
rows = db.execute("select start, end, streamId, shortName from CUPTI_ACTIVITY_KIND_KERNEL order by start").fetchall()
by = collections.defaultdict(list)
for s, e, st, n in rows: by[st].append((s, e, names.get(n, str(n))))
for st, ks in sorted(by.items(), key=lambda x: -len(x[1]))[:2]:
    n = len(ks); ks = ks[n // 10: n - n // 10]
    if len(ks) < 10: continue
    span = ks[-1][1] - ks[0][0]; busy = sum(e - s for s, e, _ in ks)
    gaps = [ks[i + 1][0] - ks[i][1] for i in range(len(ks) - 1)]
    agg = collections.defaultdict(lambda: [0, 0, 0])   # time, count, gap after
    for i, (s, e, nm) in enumerate(ks):
        a = agg[nm[:60]]; a[0] += e - s; a[1] += 1
        if i < len(gaps): a[2] += max(0, gaps[i])
    print(f"stream {st}: kernels {len(ks)} span {span/1e6:.2f} ms busy {busy/1e6:.2f} ms gaps {sum(max(0,g) for g in gaps)/1e6:.3f} ms "
          f"({100*sum(max(0,g) for g in gaps)/span:.1f}% of span), overlap(neg gaps) {sum(-g for g in gaps if g < 0)/1e6:.3f} ms")
    gs = sorted(gaps); print(f"   gap us: p10 {gs[len(gs)//10]/1e3:.2f} median {gs[len(gs)//2]/1e3:.2f} p90 {gs[9*len(gs)//10]/1e3:.2f} max {gs[-1]/1e3:.2f}")
    for nm, (t, c, ga) in sorted(agg.items(), key=lambda x: -x[1][0])[:14]:
        print(f"   {t/span*100:5.1f}%  n={c:5d}  avg {t/c/1e3:7.2f} us  gap-after avg {ga/c/1e3:5.2f} us  {nm}")
