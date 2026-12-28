"""fa3sw_an.py -- verdict of docs/fa3-switch-prereg.md. usage: python3 fa3sw_an.py OUTDIR      OUTDIR/rate4 (4 reps, judged) and OUTDIR/rate35 (2 reps at 3.5 req/s, record only)"""
import glob, json, math, statistics as st, sys
O = sys.argv[1]; A = ["S", "N", "Q", "W"]; T, P = 1090.0, 28.2
def load(d):
    D, bad = {}, []
    for f in sorted(glob.glob(f"{O}/{d}/r[0-9]_*.json")):
        b = json.load(open(f)); k = (int(b["name"].split("_")[0][1:]), b["arm"])
        if b["pure"] and all(x["ok"] for x in b["results"]) and len(b["results"]) == b["n"]: D[k] = b
        else: bad.append(b["name"])
    return D, bad
def att(b, f=1.0): return [x["ttft"] <= T * f and x["tpot"] <= P * f for x in sorted(b["results"], key=lambda x: x["i"])]
def table(d):
    D, bad = load(d); R = sorted({r for r, _ in D if all((r, a) in D for a in A)}); print(f"\n== {d}: complete reps {R}, invalid blocks {bad}")
    if not R: return None
    print("| arm | within targets | x0.8 | x1.25 | TTFT miss | TPOT miss | both | TTFT p50 | TTFT p99 | TPOT p50 | TPOT p99 | ITL p99 | N share of calls |\n|--|" + "--:|" * 12); H = {}
    for a in A:
        x = [y for r in R for y in D[r, a]["results"]]; n = len(x); H[a] = [100 * st.mean(att(D[r, a])) for r in R]; pool = lambda f: 100 * sum(sum(att(D[r, a], f)) for r in R) / n
        q = lambda v, p: sorted(v)[min(len(v) - 1, int(p * len(v)))]; mt = [y["ttft"] > T for y in x]; mp = [y["tpot"] > P for y in x]; c = [sum(D[r, a]["calls"][k] for r in R) for k in range(4)]
        print(f"| {a} | {pool(1):.1f}% | {pool(.8):.1f}% | {pool(1.25):.1f}% | {sum(mt)} | {sum(mp)} | {sum(u and v for u, v in zip(mt, mp))} | {q([y['ttft'] for y in x], .5):.0f} | {q([y['ttft'] for y in x], .99):.0f} | {q([y['tpot'] for y in x], .5):.2f} | {q([y['tpot'] for y in x], .99):.2f} | {q([g for y in x for g in y['gaps']], .99):.2f} | {100 * c[2] / sum(c):.0f}% |")
    print("per rep, %:", "; ".join(f"{a} " + " ".join(f"{h:.0f}" for h in H[a]) for a in A))
    for a in A[1:]:
        u = sum(x and not y for r in R for x, y in zip(att(D[r, a]), att(D[r, "S"]))); v = sum(y and not x for r in R for x, y in zip(att(D[r, a]), att(D[r, "S"]))); m = u + v
        p = min(1, 2 * sum(math.comb(m, k) for k in range(min(u, v) + 1)) / 2 ** m) if m else 1; print(f"   {a} against S, same requests: gained {u}, lost {v} (sign test p {p:.3f}; requests in one block are not independent)")
    return {a: st.mean(H[a]) for a in A}, H, R, bad
r = table("rate4"); table("rate35"); print()
if r is None: print("INVALID: no complete rep"); sys.exit(1)
M, H, R, bad = r; best = max(M["S"], M["N"]); valid = len(R) >= 3 and not bad
for a in ("Q", "W"):
    g = M[a] - best; wins = sum(x >= y for x, y in zip(H[a], H["S"])); v = "WORTH IT" if g >= 5 and wins >= math.ceil(.75 * len(R)) else "CLOSED" if g < 2 else "RECORD ONLY"
    print(f"VERDICT {a}: {v if valid else 'INVALID (' + v + ')'}  {M[a]:.1f}% against best fixed {best:.1f}% ({g:+.1f} points), >= S in {wins}/{len(R)} reps")
