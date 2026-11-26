"""joint_breakdown.py -- why an arm fails the joint SLO at a rate point: per-request TTFT vs per-request P99 TBT,
and whether TBT spikes coincide with other requests' prefills (send times reconstructed by arrivals.py).
usage: python3 joint_breakdown.py <ref solo json> <label>=<rate json>:<seed>:<rate> [...]
TBT in step mode (equal adjacent ITLs merged into one delivery, as score_multi.py TBT=step)."""
import json, statistics as st, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from arrivals import send_times

def pct(v, q):
    v = sorted(v); return v[min(len(v) - 1, int(q * len(v)))] if v else float("nan")

def deliveries(l):
    out = []
    for g in l:
        if out and g == out[-1][2]: out[-1] = (out[-1][0] + g, out[-1][1] + 1, g)
        else: out.append((g, 1, g))
    return [a for a, _, _ in out]

ref = json.load(open(sys.argv[1]))
T = pct([sum(l) / len(l) for l in ref["itls"] if l], .5) * 1e3
pairs = sorted((il, t * 1e3) for il, t in zip(ref["input_lens"], ref["ttfts"]) if t)
TS = st.median([t for _, t in pairs])   # (c): all inputs ~8192
print(f"T_iter {T:.2f} ms, TTFT_solo {TS:.0f} ms; TTFT limit {7.5*TS:.0f} ms, TBT limit 5*T_iter = {5*T:.1f} ms")
for spec in sys.argv[2:]:
    lab, rest = spec.split("=", 1); f, seed, rate = rest.split(":")
    j = json.load(open(f)); n = len(j["ttfts"]); s0 = send_times(int(seed), float(rate), n)
    R = []
    for i, (t, l) in enumerate(zip(j["ttfts"], j["itls"])):
        if not t or not l: continue
        d = deliveries([x * 1e3 for x in l])
        R.append(dict(i=i, send=s0[i] * 1e3, ttft=t * 1e3, d=d, p99=pct(d, .99)))
    allg = [g for r in R for g in r["d"]]
    rate_p99 = pct(allg, .99)
    ft = [r for r in R if r["ttft"] > 7.5 * TS]; fb = [r for r in R if r["p99"] > 5 * T]
    both = [r for r in R if r["ttft"] > 7.5 * TS and r["p99"] > 5 * T]
    att = sum(1 for r in R if r["ttft"] <= 7.5 * TS) / len(R) if rate_p99 <= 5 * T else 0.0
    print(f"\n== {lab} ({len(R)} requests, {rate} req/s)")
    print(f"  joint attainment {att:.2f}; rate-level P99 TBT {rate_p99:.1f} ms ({rate_p99/T:.1f} x T_iter) -> {'PASS' if rate_p99 <= 5*T else 'FAIL'} the 5*T_iter cap")
    print(f"  requests failing: TTFT only {len(ft)-len(both)}, per-request P99 TBT only {len(fb)-len(both)}, both {len(both)}  (of {len(R)})")
    tt = [r["ttft"] for r in R]; rp = [r["p99"] for r in R]
    print(f"  TTFT p50 {pct(tt,.5):.0f} p90 {pct(tt,.9):.0f} max {max(tt):.0f} ms; per-request P99 TBT p50 {pct(rp,.5):.1f} p90 {pct(rp,.9):.1f} max {max(rp):.1f} ms")
    print(f"  TBT samples > 5*T_iter: {sum(g > 5*T for g in allg)} of {len(allg)} ({sum(g > 5*T for g in allg)/len(allg):.2%}); largest {sorted(allg)[-5:]}")
    # prefill windows: request k's prefill finishes at send+ttft; approximate its execution as the last TTFT_solo before that
    win = sorted((r["send"] + r["ttft"] - TS, r["send"] + r["ttft"]) for r in R)
    def in_prefill(a, b, own):
        return any(x < b and y > a for x, y in win if not (abs(y - own) < 1e-6))
    spikes, cover_t, tot_t, sp_in = 0, 0.0, 0.0, 0
    for r in R:
        tcur = r["send"] + r["ttft"]
        for g in r["d"]:
            a, b = tcur, tcur + g
            hit = in_prefill(a, b, r["send"] + r["ttft"])
            tot_t += g; cover_t += g if hit else 0
            if g > 5 * T:
                spikes += 1; sp_in += hit
            tcur = b
    print(f"  TBT gaps > 5*T_iter that overlap another request's prefill window: {sp_in}/{spikes} ({sp_in/max(1,spikes):.0%}); "
          f"share of all decode time that overlaps a prefill window: {cover_t/tot_t:.0%}")
