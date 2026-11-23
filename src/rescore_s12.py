"""Re-score SGLang bench_serving --output-details JSON under paper-style SLOs (DistServe/semi-PD per-request mean TPOT, and per-token deadlines).
Usage: python3 rescore_s12.py <dir with chunk4k.json chunk8k.json pd_spread.json pd_prio.json>. Drops first/last 10% of requests."""
import json, sys, os
d0 = sys.argv[1] if len(sys.argv) > 1 else "."
for a in ["chunk4k", "chunk8k", "pd_spread", "pd_prio"]:
    d = json.load(open(os.path.join(d0, a + ".json")))
    tt, itl = d["ttfts"], d["itls"]
    n = len(tt); lo, hi = int(n * .1), int(n * .9)
    tpot = [sum(x) / len(x) if x else 0 for x in itl]
    allg = sorted(g for x in itl[lo:hi] for g in x)
    q = lambda v, p: v[int(len(v) * p)]
    tp = sorted(t * 1000 for t in tpot[lo:hi]); tf = sorted(t * 1000 for t in tt[lo:hi])
    def att(T, P):
        return sum(1 for i in range(lo, hi) if tt[i] * 1000 <= T and itl[i] and tpot[i] * 1000 <= P) / (hi - lo)
    def dl(T, P):  # every token meets deadline TTFT + (i-1)*TBT
        c = 0
        for i in range(lo, hi):
            s = tt[i]; ok = s * 1000 <= T
            for k, g in enumerate(itl[i]):
                s += g
                if s * 1000 > T + (k + 1) * P: ok = False; break
            c += ok
        return c / (hi - lo)
    print(f"{a:10s} n={n} TPOT p50/p90/p99 {q(tp,.5):.1f}/{q(tp,.9):.1f}/{q(tp,.99):.1f}  TTFT p50/p90 {q(tf,.5):.0f}/{q(tf,.9):.0f}  allTBT p99 {q(allg,.99)*1000:.1f}  "
          f"att(2s,25ms) {att(2000,25):.2f} att(2s,30) {att(2000,30):.2f} att(1s,25) {att(1000,25):.2f}  deadline(2s,50) {dl(2000,50):.2f} (2s,25) {dl(2000,25):.2f}")
