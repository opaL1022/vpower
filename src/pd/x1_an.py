# x1_an.py -- X1 tables: HBM read bandwidth vs SM count (x1bw final phase) and real decode kernels vs SM count (x1dec)
# usage: python3 x1_an.py <x1 dir with x1.csv> [<pqh dir with x1dec.jsonl>]
import csv, json, statistics, sys, os, collections
d = sys.argv[1]
rows = [r for r in csv.DictReader(open(os.path.join(d, "x1.csv"))) if r["phase"] == "final"]
g = collections.defaultdict(list); cfg = {}
for r in rows:
    k = (r["kind"], int(r["nsm"])); g[k].append(float(r["gbps"])); cfg[k] = r["cfg"]
nsms = sorted({k[1] for k in g})
peak = max(statistics.median(v) for v in g.values())
print(f"peak (best median over all kinds/SM counts): {peak:.0f} GB/s\n")
print("| SMs | LDG GB/s (median [min-max]) | best LDG config | TMA bulk GB/s | best TMA config | LDG % of peak | TMA % of peak |")
print("|--:|--:|--|--:|--|--:|--:|")
for n in nsms:
    a, b = g[("ldg", n)], g[("tma", n)]
    print(f"| {n} | {statistics.median(a):.0f} [{min(a):.0f}-{max(a):.0f}] | {cfg[('ldg', n)]} | {statistics.median(b):.0f} [{min(b):.0f}-{max(b):.0f}] | "
          f"{cfg[('tma', n)]} | {statistics.median(a)/peak*100:.0f}% | {statistics.median(b)/peak*100:.0f}% |")
for kind in ("ldg", "tma"):
    for f in (0.8, 0.9):
        n = next((n for n in nsms if statistics.median(g[(kind, n)]) >= f * peak), None)
        print(f"- {kind}: fewest SMs reaching {int(f*100)}% of peak: {n}")
if len(sys.argv) > 2:
    R = [json.loads(l) for l in open(os.path.join(sys.argv[2], "x1dec.jsonl")) if l.strip()]
    h = collections.defaultdict(list)
    for r in R:
        if r["qa_ok"]:
            h[(r["bs"], r["nsm"])].append(r)
    print("\n### real decode kernels on an SM-limited green context (48 layers, ms; median of reps)")
    for bs in sorted({k[0] for k in h}):
        full = max(k[1] for k in h if k[0] == bs)
        fm = lambda n, key: statistics.median([r["keys"][key] for r in h[(bs, n)]])
        ft = lambda n: statistics.median([r["total"] for r in h[(bs, n)]])
        print(f"\nbs={bs}")
        print("| SMs | step | fused_moe (mlp) | vs full | FA3 decode (attn) | vs full |")
        print("|--:|--:|--:|--:|--:|--:|")
        for n in sorted({k[1] for k in h if k[0] == bs}):
            print(f"| {n} | {ft(n):.2f} | {fm(n,'mlp'):.2f} | {(fm(n,'mlp')/fm(full,'mlp')-1)*100:+.0f}% | {fm(n,'attn'):.2f} | {(fm(n,'attn')/fm(full,'attn')-1)*100:+.0f}% |")
