"""stall_timing.py -- where do long TBT stalls fall relative to other requests' prefill completion (first token =
merge into the decode batch in the PD loop)? Client-side timeline only: send times rebuilt from the bench seed
(arrivals.send_times, sharegpt/TEXTPOOL runs), first token of request j at send_j + ttft_j, token k of request i at
send_i + ttft_i + sum(itl[:k]).
For each stall (delivery gap > K*T_iter, step mode) we take the gap [a, b] and find the nearest first-token time
c_j of ANOTHER request: class 'merge' if a - W <= c_j <= b + W (the gap contains / touches a merge, W ms slack),
'execution' if some c_j lies in (b + W, b + W + P] (the gap ends during the P ms before a later merge = that
prefill's execution), else 'other'. Baselines: the same classification for all decode time (fraction of gap-time).
usage: stall_timing.py <ref solo json> <label>=<json>:<seed>:<rate> ...   [env K=5 W=5 P=150]"""
import json, os, sys, bisect, statistics as st
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from arrivals import send_times
K = float(os.environ.get("K", 5)); W = float(os.environ.get("W", 5)); P = float(os.environ.get("P", 150))

def pct(v, q):
    v = sorted(v); return v[min(len(v) - 1, int(q * len(v)))]

def deliveries(l):
    out = []
    for g in l:
        if out and g == out[-1][1]: out[-1] = (out[-1][0] + g, g)
        else: out.append((g, g))
    return [a for a, _ in out]

ref = json.load(open(sys.argv[1])); T = pct([sum(l) / len(l) for l in ref["itls"] if l], .5) * 1e3
print(f"T_iter {T:.2f} ms; stall = gap > {K:g}*T_iter = {K*T:.1f} ms; merge slack W={W:g} ms; execution window P={P:g} ms before a merge")
for spec in sys.argv[2:]:
    lab, rest = spec.split("=", 1); f, seed, rate = rest.split(":")
    j = json.load(open(f)); s = send_times(int(seed), float(rate), len(j["ttfts"]))
    reqs = [(i, s[i] * 1e3, t * 1e3, deliveries([x * 1e3 for x in l])) for i, (t, l) in enumerate(zip(j["ttfts"], j["itls"])) if t and l]
    firsts = sorted((snd + t, i) for i, snd, t, _ in reqs); fc = [c for c, _ in firsts]
    cnt = {"merge": [0, 0.0], "execution": [0, 0.0], "other": [0, 0.0]}; tot = [0, 0.0]; mags = {"merge": [], "execution": [], "other": []}
    for i, snd, t, d in reqs:
        a = snd + t
        for g in d:
            b = a + g
            lo = bisect.bisect_left(fc, a - W); hi = bisect.bisect_right(fc, b + W)
            near = [firsts[k][1] for k in range(lo, hi) if firsts[k][1] != i]
            if near: cls = "merge"
            else:
                lo2 = bisect.bisect_right(fc, b + W); hi2 = bisect.bisect_right(fc, b + W + P)
                cls = "execution" if any(firsts[k][1] != i for k in range(lo2, hi2)) else "other"
            cnt[cls][1] += g; tot[1] += g
            if g > K * T:
                cnt[cls][0] += 1; tot[0] += 1; mags[cls].append(g)
            a = b
    print(f"\n== {lab}: {tot[0]} stalls")
    for c in ("merge", "execution", "other"):
        n, tt = cnt[c]; m = mags[c]
        print(f"  {c:9s}: stalls {n:5d} ({n/max(1,tot[0]):5.1%})  | share of all decode time {tt/tot[1]:5.1%}"
              + (f"  | stall size p50 {st.median(m):.1f} max {max(m):.1f} ms" if m else ""))
