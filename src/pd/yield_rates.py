"""yield_rates.py -- per-rate latency table for the SLO-slack yield experiment (pd/MEASURE.md "依 SLO 餘裕讓 prefill").
usage: python3 yield_rates.py <ref solo json> <label>=<glob of rate jsons> [...]
Per arm and rate (bench_serving --output-details JSONs, all successful requests, no trimming):
  TTFT p50 / p99 (ms), P99 TBT over all inter-token gaps (ms, bench_serving per-token split = score_multi TBT=token),
  mean TPOT p50 (ms), output throughput (tok/s, from the bench JSON), v1 attainment at k = 7.5 and 10
  (TTFT <= k*TTFT_solo(L) and TPOT <= k*TPOT_solo, same ref / interpolation as score_multi.py), and the share of
  v1 (k=7.5) misses that fail TTFT only / TPOT only / both."""
import bisect, glob, json, re, statistics as st, sys

def pct(v, q):
    v = sorted(v); return v[min(len(v) - 1, int(q * len(v)))] if v else float("nan")

ref = json.load(open(sys.argv[1]))
rl = [l for l in ref["itls"] if l]
TPOT_SOLO = pct([sum(l) / len(l) for l in rl], .5) * 1e3
pairs = sorted((il, t * 1e3) for il, t in zip(ref.get("input_lens", [0] * len(ref["ttfts"])), ref["ttfts"]) if t)
xs = sorted(set(p[0] for p in pairs)); ys = [st.median([t for il, t in pairs if il == L]) for L in xs]

def ttft_solo(L):
    if len(xs) == 1: return ys[0]
    i = bisect.bisect_left(xs, L)
    if i <= 0: return ys[0]
    if i >= len(xs): return ys[-1]
    return ys[i - 1] + (ys[i] - ys[i - 1]) * (L - xs[i - 1]) / (xs[i] - xs[i - 1])

print(f"ref: TPOT_solo {TPOT_SOLO:.2f} ms; TTFT_solo median {st.median(ys):.1f} ms")
print("| arm | rate | n | TTFT p50 | TTFT p99 | P99 TBT | TPOT p50 | out tok/s | v1 k=7.5 | v1 k=10 | k=7.5 misses TTFT/TPOT/both |")
print("|--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--|")
for sp in sys.argv[2:]:
    lab, g = sp.split("=", 1)
    pts = []
    for f in glob.glob(g):
        m = re.search(r"\.r([0-9.]+)\.json$", f)
        if m: pts.append((float(m.group(1)), f))
    for r, f in sorted(pts):
        j = json.load(open(f))
        il = j.get("input_lens") or [0] * len(j["ttfts"])
        R = [(L, t * 1e3, [x * 1e3 for x in l]) for L, t, l in zip(il, j["ttfts"], j["itls"]) if t and l]
        tt = [t for _, t, _ in R]; tbt = [g for _, _, l in R for g in l]; tp = [sum(l) / len(l) for _, _, l in R]
        def att(k):
            return sum(1 for L, t, l in R if t <= k * ttft_solo(L) and sum(l) / len(l) <= k * TPOT_SOLO) / len(R)
        a = b = c = 0
        for L, t, l in R:
            ft = t > 7.5 * ttft_solo(L); fp = sum(l) / len(l) > 7.5 * TPOT_SOLO
            a += ft and not fp; b += fp and not ft; c += ft and fp
        print(f"| {lab} | {r:g} | {len(R)} | {pct(tt, .5):.0f} | {pct(tt, .99):.0f} | {pct(tbt, .99):.1f} | {pct(tp, .5):.2f} | "
              f"{j.get('output_throughput', float('nan')):.0f} | {att(7.5):.3f} | {att(10):.3f} | {a}/{b}/{c} |")
