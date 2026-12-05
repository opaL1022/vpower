"""Per-event check of the (c) yield invariant (12-05 night) on a pyhook45 steplog with `dl` (decode launch CPU times, same order
as `d` = (bs, gpu ms)) and `ye` (yield end CPU time, ms; start = end - ms).
For each yield [s, e]: (1) decode steps launched inside it (should be none: the scheduler is in the yield loop);
(2) the latest decode step launched before s and its GPU ms: if launch + gpu ms > s, that step's GPU time (if it started at launch,
the earliest it can) overlaps the yield -> upper bound of overlap; the yield clock only starts when the last *recorded* step has
completed (_dec_idle), so overlap means a step was running that the probe did not see.
usage: python3 yield_overlap.py <steplog.jsonl>"""
import json, sys, bisect
L = [], []; Y = []
for x in open(sys.argv[1]):
    w = json.loads(x)
    for (b, g), t in zip(w.get('d', []), w.get('dl', [])):
        L[0].append(t); L[1].append(g)
    Y += [(e - ms / 1e3, e, ms) for e, ms in w.get('ye', [])]
if not Y or not L[0]:
    sys.exit(f"no ye / dl fields (yields {len(Y)}, steps {len(L[0])})")
o = sorted(range(len(L[0])), key=lambda k: L[0][k]); T = [L[0][k] for k in o]; G = [L[1][k] for k in o]
inside = 0; ov = 0.0; nov = 0; ytot = sum(m for _, _, m in Y)
for s, e, ms in Y:
    j0 = bisect.bisect_right(T, s); j1 = bisect.bisect_left(T, e)
    inside += max(0, j1 - j0)
    if j0 > 0:
        end = T[j0 - 1] + G[j0 - 1] / 1e3
        if end > s:
            nov += 1; ov += min(end, e) - s
print(f"yields {len(Y)} ({ytot / 1e3:.2f} s), decode steps {len(T)}; steps launched inside a yield: {inside}; "
      f"yields overlapping the previous step's GPU interval (launch + gpu ms, an upper bound): {nov}, {ov:.2f} s = {100 * ov * 1e3 / ytot:.1f}% of yield time")
