"""stepcopy_an.py -- do same-GPU copies on the serving decode stream wait behind prefill kernels? (rules: docs/step-copy-prereg.md)
usage: python3 stepcopy_an.py <window>.sqlite [fused_moe kernels per decode step, default 96 = 48 layers x 2] [NVTX range]     (python sqlite3 only)
wait of an op = its GPU start - max(end of the previous op on the same stream, start of the API call that issued it); >= 0. A wait on another
stream's event is included (cannot be told apart), so the split "prefill kernel running when the op became ready / not" is printed as well."""
import bisect, collections, sqlite3, statistics as st, sys
c = sqlite3.connect(sys.argv[1]); PER = int(sys.argv[2]) if len(sys.argv) > 2 else 96
q = lambda s: c.execute(s).fetchall(); N = dict(q("select id, value from StringIds")); tabs = {r[0] for r in q("select name from sqlite_master where type='table'")}
api = dict(q("select correlationId, min(start) from CUPTI_ACTIVITY_KIND_RUNTIME group by correlationId")) if "CUPTI_ACTIVITY_KIND_RUNTIME" in tabs else {}
def gcol(t): return "graphNodeId" if "graphNodeId" in {r[1] for r in q(f"pragma table_info({t})")} else "0"
K = [(s, e, sid, N.get(n, "?"), g, cor, bool(gn)) for s, e, sid, n, g, cor, gn in q(f"select start, end, streamId, shortName, gridX*gridY*gridZ, correlationId, {gcol('CUPTI_ACTIVITY_KIND_KERNEL')} from CUPTI_ACTIVITY_KIND_KERNEL")]
KIND = {1: "H2D", 2: "D2H", 8: "D2D", 10: "P2P"}
M = [(s, e, sid, f"memcpy {KIND.get(k, k)}", b, cor, bool(gn)) for s, e, sid, k, b, cor, gn in q(f"select start, end, streamId, copyKind, bytes, correlationId, {gcol('CUPTI_ACTIVITY_KIND_MEMCPY')} from CUPTI_ACTIVITY_KIND_MEMCPY")] if "CUPTI_ACTIVITY_KIND_MEMCPY" in tabs else []
if len(sys.argv) > 3:      # restrict to one NVTX range (validation on the g2split trace)
    a0, a1 = next((s, e) for s, e, t, i in q("select start, end, text, textId from NVTX_EVENTS where end is not null") if (t or N.get(i, "")) == sys.argv[3])
    K = [x for x in K if a0 <= x[0] and x[1] <= a1]; M = [x for x in M if a0 <= x[0] and x[1] <= a1]
moe = collections.defaultdict(list)
for k in K:
    if "fused_moe" in k[3]: moe[k[2]].append(k[4])
if len(moe) < 2: sys.exit(f"need two streams with fused_moe kernels, got {dict((k, len(v)) for k, v in moe.items())}")
dec = max(moe, key=lambda s: len(moe[s])); pre = max((s for s in moe if s != dec), key=lambda s: sum(moe[s]))      # decode launches the most MoE kernels
by = collections.defaultdict(list)
for x in K + M: by[x[2]].append(x)
for v in by.values(): v.sort()
t0 = min(x[0] for x in by[dec]); t1 = max(x[1] for x in by[dec]); steps = len(moe[dec]) / PER; per = (t1 - t0) / 1e6 / steps
print(f"== {sys.argv[1].split('/')[-1]}: window {(t1 - t0) / 1e9:.2f} s, {len(K)} kernels, {len(M)} memcpys, api rows {len(api)}, decode stream {dec}, prefill stream {pre}, {steps:.0f} decode steps, {per:.2f} ms per step")
g = sorted(moe[dec]); print(f"   decode fused_moe grid p10/p50/p90 {g[len(g) // 10]}/{g[len(g) // 2]}/{g[9 * len(g) // 10]}; prefill grid p50 {st.median(moe[pre]):.0f}")
P = [x for x in by[pre] if x[1] - x[0] > 2000]; ps = [x[0] for x in P]
print(f"   prefill kernels cover {sum(max(0, min(x[1], t1) - max(x[0], t0)) for x in P) / (t1 - t0):.0%} of the window")
def prefill_at(t): i = bisect.bisect_right(ps, t) - 1; return P[i] if i >= 0 and P[i][1] > t else None
print("   same-GPU memcpys per stream:", {s: sum(1 for x in v if x[3] == "memcpy D2D") for s, v in by.items() if any(x[3] == "memcpy D2D" for x in v)})
agg = collections.defaultdict(list)
for i, x in enumerate(by[dec]):
    if i == 0: continue
    ready = max(by[dec][i - 1][1], api.get(x[5], 0)); w = max(0, x[0] - ready) / 1e3; p = prefill_at(ready)
    agg[x[3], "graph" if x[6] else "eager"].append((w, (x[1] - x[0]) / 1e3, p is not None, p is not None and abs(x[0] - p[1]) < 20000, p[3] if p else "", x[4]))
print("   | op on the decode stream | where | n / step | dur us | wait us mean | p90 | wait ms / step | wait us, prefill running | not running | of the long waits (>50 us), start within 20 us of the end of the prefill kernel they met |")
print("   |--|--|--:|--:|--:|--:|--:|--:|--:|--:|")
tot = lambda v: sum(z[0] for z in v) / 1e3 / steps; f = lambda v: f"{st.mean(v):.1f}" if v else "-"
rows = sorted(agg.items(), key=lambda kv: -tot(kv[1])); keep = [r for r in rows if "memcpy" in r[0][0]] + [r for r in rows if "memcpy" not in r[0][0]][:16]
for (n, wh), v in keep:
    w = sorted(z[0] for z in v); lg = [z for z in v if z[0] > 50]
    print(f"   | {n[:46]} | {wh} | {len(v) / steps:.2f} | {st.mean(z[1] for z in v):.1f} | {st.mean(w):.1f} | {w[int(.9 * (len(w) - 1))]:.1f} | {tot(v):.3f} | {f([z[0] for z in v if z[2]])} | {f([z[0] for z in v if not z[2]])} | {f'{sum(z[3] for z in lg)}/{len(lg)}'} |")
d2d = [z for (n, _), v in agg.items() if n == "memcpy D2D" for z in v]
if d2d: print("   D2D sizes (bytes: n):", dict(collections.Counter(z[5] for z in d2d).most_common(8)), "| prefill kernel in front:", dict(collections.Counter(z[4][:24] for z in d2d if z[0] > 50).most_common(4)))
w = tot(d2d) if d2d else 0.0; allw = sum(tot(v) for v in agg.values()); eag = sum(tot(v) for (n, wh), v in agg.items() if wh == "eager")
print(f"   TOTAL wait on the decode stream {allw:.3f} ms / step ({allw / per:.1%}); eager ops {eag:.3f}; same-GPU memcpy {w:.3f} ms / step ({w / per:.2%} of the step)")
print("   VERDICT", "WORTH FIXING" if w >= 0.2 or w / per >= 0.02 else "CLOSED" if w < 0.05 else "SMALL (report only)")
