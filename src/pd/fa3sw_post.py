"""fa3sw_post.py -- post-hoc (not preregistered): how solid is the gain of arm Q in jobs/fa3sw.job.sh? usage: python3 fa3sw_post.py OUTDIR"""
import json, random, statistics as st, sys
O = sys.argv[1]; A = ["S", "N", "Q", "W"]; X = {}
for a in A:
    for r in range(4): b = json.load(open(f"{O}/rate4/r{r}_{a}.json")); X[a, r] = [(x["ttft"], x["tpot"]) for x in sorted(b["results"], key=lambda x: x["i"])]
ok = lambda v, t=1090.0, p=28.2: [x[0] <= t and x[1] <= p for x in v]
gain = lambda a, rs, t=1090.0, p=28.2: st.mean(100 * (st.mean(ok(X[a, r], t, p)) - st.mean(ok(X["S", r], t, p))) for r in rs)
for a in ("Q", "W"):
    print(f"{a} - S, points per rep:", [round(gain(a, [r]), 1) for r in range(4)], "mean %.1f" % gain(a, range(4)), "| leaving one rep out:", [round(gain(a, [q for q in range(4) if q != r]), 1) for r in range(4)])
    g = random.Random(1); B = []
    for _ in range(4000):     # blocks of 20 consecutive requests, same blocks for both arms
        d = []
        for r in range(4):
            u, v = ok(X[a, r]), ok(X["S", r]); idx = [i for _ in range(6) for s in [g.randrange(0, 101)] for i in range(s, s + 20)]; d.append(100 * st.mean(u[i] - v[i] for i in idx))
        B.append(st.mean(d))
    B.sort(); print(f"   block bootstrap (20 requests, arrivals fixed): 95% interval {B[100]:.1f} .. {B[3899]:.1f}; share of draws >= 5 points {100 * sum(x >= 5 for x in B) / len(B):.0f}%")
print("Q - S in points for other targets (rows TTFT, columns TPOT 24 26 28.2 30 32 35 ms)")
for t in (800, 1090, 1400, 2000): print(f"   {t:5d} ms", "  ".join(f"{gain('Q', range(4), t, p):+5.1f}" for p in (24, 26, 28.2, 30, 32, 35)))
for a in A:
    v = [x for r in range(4) for x in X[a, r]]; print(f"{a}: TTFT-only miss {sum(x[0] > 1090 and x[1] <= 28.2 for x in v)}, TPOT-only miss {sum(x[0] <= 1090 and x[1] > 28.2 for x in v)}, both {sum(x[0] > 1090 and x[1] > 28.2 for x in v)}, mean total latency {st.mean(x[0] + 255 * x[1] for x in v) / 1e3:.2f} s")
