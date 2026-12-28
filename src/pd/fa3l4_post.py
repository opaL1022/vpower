"""fa3l4_post.py -- post-hoc (not preregistered): when does rule Q help, and was the L4 controller really deciding?
usage: python3 fa3l4_post.py OUTDIR_1148677 OUTDIR_1148780 (each with rate4/) L4.bwa.jsonl"""
import json, random, statistics as st, sys
ok = lambda b: 100 * st.mean(x["ttft"] <= 1090 and x["tpot"] <= 28.2 for x in b["results"])
def rate(seed, n=120, il=8192):      # the driver's generator: prompts first, then the gaps
    r = random.Random(seed)
    for _ in range(n * il): r.randrange(1000, 140000)
    g = [r.expovariate(4) for _ in range(n)]; return (n - 1) / sum(g[:-1])
R = []
for O, job in ((sys.argv[1], 1148677), (sys.argv[2], 1148780)):
    for r in range(4 if job == 1148677 else 8):
        s, q = (json.load(open(f"{O}/rate4/r{r}_{a}.json")) for a in "SQ"); assert s["seed"] == q["seed"]
        miss = lambda b: (sum(x["ttft"] > 1090 for x in b["results"]), sum(x["tpot"] > 28.2 for x in b["results"])); R.append((rate(s["seed"]), job, s["seed"], ok(s), ok(q), miss(s), miss(q)))
R.sort(); print("| arrivals/s in the block | job | seed | S within | Q within | Q - S | TTFT misses S -> Q | TPOT misses S -> Q |\n|--:|--|--|--:|--:|--:|--|--|")
for v, j, sd, s, q, a, b in R: print(f"| {v:.2f} | {j} | {sd} | {s:.1f}% | {q:.1f}% | {q - s:+.1f} | {a[0]} -> {b[0]} | {a[1]} -> {b[1]} |")
rk = lambda v: [sorted(v).index(x) + (sorted(v).count(x) - 1) / 2 for x in v]; D = [x[4] - x[3] for x in R]
def corr(x, y): a, b = st.mean(x), st.mean(y); return sum((u - a) * (v - b) for u, v in zip(x, y)) / (sum((u - a) ** 2 for u in x) * sum((v - b) ** 2 for v in y)) ** .5
print("Spearman, arrivals against Q - S: %.2f" % corr(rk([x[0] for x in R]), rk(D)), "| all 12 blocks: mean %+.1f points" % st.mean(D))
for n, f in (("< 4.0/s", lambda v: v < 4), ("4.0-4.4/s", lambda v: 4 <= v < 4.4), (">= 4.4/s", lambda v: v >= 4.4)): d = [y for x, y in zip(R, D) if f(x[0])]; print(f"   {n}: {len(d)} blocks, mean {st.mean(d):+.1f}, {[round(y, 1) for y in d]}")
h = [(x[3], x[4]) for x in R if x[3] >= 90]; print(f"blocks where S reaches 90%: {len(h)}; Q reaches 90% in {sum(q >= 90 for _, q in h)} of them. Blocks where S misses 90%: {len(R) - len(h)}; Q reaches it in {sum(x[4] >= 90 for x in R if x[3] < 90)}")
W = [json.loads(l) for l in open(sys.argv[3]) if l.endswith("}\n")]; C = [w for w in W if w["cont"]]; X = [w["x"] for w in W if "x" in w]
print(f"L4 controller: {len(W)} windows, {len(C)} contended, {sum(w['tv'] is not None and w['tl'] is not None for w in C)} with both speeds; population at the end {X[-1]['np']}, largest {max(x['np'] for x in X)}; windows spent probing {sum(x['probe'] for x in X)}, accepts {X[-1]['a']}, guards {X[-1]['g']}, resets {X[-1]['r']}; last decision-block flags {X[-1]['blk']}; rungs {sorted({w['rung'] for w in W})}")
