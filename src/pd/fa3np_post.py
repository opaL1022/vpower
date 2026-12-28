"""fa3np_post.py -- post-hoc (not preregistered) look at the blocks and the two traces of jobs/fa3np.job.sh. usage: python3 fa3np_post.py OUTDIR [SLO_TTFT_MS SLO_TPOT_MS]"""
import collections, glob, json, os, sqlite3, statistics as st, sys
O = sys.argv[1]; slo = tuple(map(float, sys.argv[2:4])) if len(sys.argv) > 3 else None; D = collections.defaultdict(dict)
for f in glob.glob(O + "/r[0-9]*_*.json"): b = json.load(open(f)); D[int(b["name"].split("_")[0][1:])][b["arm"]] = b
R = sorted(D); A = ["S", "B", "N", "M32"]
def val(b):
    x = b["results"]; e = [r["ttft"] + r["tpot"] * (b["ol"] - 1) for r in x]; dec = sum(r["tpot"] * (b["ol"] - 1) for r in x) / 1e3 / b["secs"]
    v = dict(e2e=st.median(e) / 1e3, e2e_mean=st.mean(e) / 1e3, running=dec, ttft_mean=st.mean(r["ttft"] for r in x), tpot_mean=st.mean(r["tpot"] for r in x), reqs_per_call=b["n"] * b["il"] / 4096 / (sum(b["calls"]) / 48))
    if slo: v["slo"] = 100 * sum(r["ttft"] <= slo[0] and r["tpot"] <= slo[1] for r in x) / len(x)
    return v
V = {(r, a): val(D[r][a]) for r in R for a in A}; K = list(V[R[0], "S"])
print("median over reps\n| arm | " + " | ".join(K) + " |"); [print(f"| {a} | " + " | ".join(f"{st.median(V[r, a][k] for r in R):.2f}" for k in K) + " |") for a in A]
print("paired change against S, %, median [min, max]"); [print(f"| {a} | " + " | ".join((lambda v: f"{st.median(v):+.1f} [{min(v):+.1f}, {max(v):+.1f}]")([100 * (V[r, a][k] / V[r, 'S'][k] - 1) for r in R]) for k in ("e2e", "e2e_mean", "running", "ttft_mean", "tpot_mean")) + " |") for a in A[1:]]
g = O + "/gpu.csv"
if os.path.exists(g):
    import time
    G = []
    for l in open(g):
        p = [x.strip() for x in l.split(",")]
        try: G.append((time.mktime(time.strptime(p[0].split(".")[0], "%Y/%m/%d %H:%M:%S")), float(p[1]), float(p[2]), int(p[4], 16)))
        except Exception: pass
    for a in A:
        s = [x for r in R for x in G if D[r][a]["epoch"] + 3 < x[0] < D[r][a]["epoch"] + 28]
        if s: print(f"   gpu {a}: clock p50 {st.median(x[1] for x in s):.0f} MHz, power p50 {st.median(x[2] for x in s):.0f} W, power-capped samples {100 * sum(bool(x[3] & 4) for x in s) / len(s):.0f}%")
for a in ("S", "N"):
    p = f"{O}/trace_{a}.sqlite"
    if not os.path.exists(p): continue
    c = sqlite3.connect(p); N = dict(c.execute("select id, value from StringIds")); by = collections.defaultdict(list); moe = collections.Counter()
    for s, e, sid, n, gr in c.execute("select start, end, streamId, shortName, gridX*gridY*gridZ from CUPTI_ACTIVITY_KIND_KERNEL"):
        by[sid].append((s, e, N[n], gr))
        if "fused_moe" in N[n]: moe[sid] += 1
    dec = max(moe, key=moe.get); pre = max((s for s in moe if s != dec), key=lambda s: sum(x[3] for x in by[s] if "fused_moe" in x[2])); P = sorted(by[pre]); F = [x for x in P if "device_kernel" in x[2]]; d = [(x[1] - x[0]) / 1e6 for x in F]
    span = (P[-1][1] - P[0][0]) / 1e6; busy = sum(x[1] - x[0] for x in P) / 1e6; tiles = [x[3] for x in F]
    print(f"   trace {a}: {len(F)} prefill FA3 kernels, grid p50 {st.median(tiles):.0f}, duration mean {st.mean(d):.2f} p50 {st.median(d):.2f} max {max(d):.2f} ms; prefill kernels busy {100 * busy / span:.0f}% of the window; prefill kernel time per FA3 call: FA3 {st.mean(d):.2f}, all kernels {busy / len(F):.2f} ms")
