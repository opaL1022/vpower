"""stepcopy_post.py -- post-hoc (not preregistered): where the decode step goes in a serving trace. usage: python3 stepcopy_post.py <window>.sqlite
wait  = GPU start - max(end of the previous op on the stream, API start), booked to the prefill kernel running when the op became ready
slow  = duration - median duration of the same (kernel, grid) with < 5 % prefill overlap in the same window (>= 5 samples, else not counted), booked to the
        prefill kernel that overlaps the op the longest"""
import bisect, collections, sqlite3, statistics as st, sys
c = sqlite3.connect(sys.argv[1]); q = lambda s: c.execute(s).fetchall(); N = dict(q("select id, value from StringIds"))
api = dict(q("select correlationId, min(start) from CUPTI_ACTIVITY_KIND_RUNTIME group by correlationId"))
K = [(s, e, sid, N[n], g, cor) for s, e, sid, n, g, cor in q("select start, end, streamId, shortName, gridX*gridY*gridZ, correlationId from CUPTI_ACTIVITY_KIND_KERNEL")]
M = [(s, e, sid, f"memcpy{k}", b, cor) for s, e, sid, k, b, cor in q("select start, end, streamId, copyKind, bytes, correlationId from CUPTI_ACTIVITY_KIND_MEMCPY")]
by = collections.defaultdict(list); moe = collections.defaultdict(list)
for x in K + M: by[x[2]].append(x)
for x in K:
    if "fused_moe" in x[3]: moe[x[2]].append(x[4])
dec = max(moe, key=lambda s: len(moe[s])); pre = max((s for s in moe if s != dec), key=lambda s: sum(moe[s])); D = sorted(by[dec]); P = sorted(x for x in by[pre] if x[1] > x[0])
steps = len(moe[dec]) / 96; per = (D[-1][1] - D[0][0]) / 1e6 / steps; ps = [x[0] for x in P]
def cls(n): return "FA3 attention" if "device_kernel" in n else "fused_moe" if "fused_moe" in n else "DeepGEMM" if "deep_gemm" in n or "fp8_gemm" in n else "small kernels"
def over(s, e):
    i = max(0, bisect.bisect_right(ps, s) - 1); o = collections.Counter()
    while i < len(P) and P[i][0] < e:
        v = min(e, P[i][1]) - max(s, P[i][0]); i += 1
        if v > 0: o[cls(P[i - 1][3])] += v
    return o
base = collections.defaultdict(list); ov = []
for x in D:
    o = over(x[0], x[1]); ov.append(o)
    if sum(o.values()) < 0.05 * max(1, x[1] - x[0]): base[x[3], x[4]].append(x[1] - x[0])
base = {k: st.median(v) for k, v in base.items() if len(v) >= 5}
def dcls(n): return "attention (v3 / FA3)" if "_vp_dec" in n or "device_kernel" in n else "MoE (fused_moe)" if "fused_moe" in n else "DeepGEMM qkv+o" if "fp8_gemm" in n else "router GEMM (nvjet)" if "nvjet" in n else "norms" if "norm" in n else "FP8 quant" if "quant" in n else "other small"
W, S, WD, SD, lw = collections.Counter(), collections.Counter(), collections.Counter(), collections.Counter(), []; busy = cov = tot = 0
for i, x in enumerate(D):
    d = x[1] - x[0]; busy += d
    if i:
        ready = max(D[i - 1][1], api.get(x[5], 0)); w = max(0, x[0] - ready); j = bisect.bisect_right(ps, ready) - 1; hit = j >= 0 and P[j][1] > ready
        W[cls(P[j][3]) if hit else "no prefill kernel"] += w; WD[dcls(x[3])] += w
        if hit and w > 50000: lw.append((w / 1e3, cls(P[j][3])))
    tot += d
    if (x[3], x[4]) in base:
        cov += d
        if ov[i] and sum(ov[i].values()) >= 0.05 * d: v = d - base[x[3], x[4]]; S[ov[i].most_common(1)[0][0]] += v; SD[dcls(x[3])] += v
m = lambda v: v / 1e6 / steps
print(f"== {sys.argv[1].split('/')[-1]}: {steps:.0f} steps, {per:.2f} ms per step = kernels {m(busy):.2f} + waits {m(sum(W.values())):.2f} + stream idle (nothing issued) {per - m(busy) - m(sum(W.values())):.2f}")
sh = lambda C: ", ".join(f"{k} {m(v):.2f}" for k, v in C.most_common() if abs(m(v)) >= 0.005)
pt = collections.Counter()
for x in P: pt[cls(x[3])] += x[1] - x[0]
print("   prefill kernel time share:", ", ".join(f"{k} {v / sum(pt.values()):.0%}" for k, v in pt.most_common()))
inw = collections.Counter()
for x in P: inw[cls(x[3])] += max(0, min(x[1], D[-1][1]) - max(x[0], D[0][0]))
print("   extra decode time (waits + slower kernels) per ms of prefill kernel time:", ", ".join(f"{k} {(W[k] + S[k]) / v:.2f} ({m(W[k] + S[k]):.2f} / {m(v):.2f} ms per step)" for k, v in inw.most_common()))
print("   waits, ms / step, by the prefill kernel met     :", sh(W)); print("   waits, ms / step, by decode op                  :", sh(WD))
print(f"   slower kernels, ms / step, by the prefill kernel:", sh(S), f"(total {m(sum(S.values())):.2f}; reference exists for {cov / tot:.0%} of kernel time)"); print("   slower kernels, ms / step, by decode op         :", sh(SD))
g = collections.defaultdict(list); [g[k].append(w) for w, k in lw]
print("   single waits > 50 us:", ", ".join(f"{k}: {len(v) / steps:.2f} per step, mean {st.mean(v):.0f} us, max {max(v):.0f} us, together {sum(v) / 1e3 / steps:.2f} ms / step" for k, v in sorted(g.items(), key=lambda t: -sum(t[1]))))
for sid in by:
    v = sorted(x for x in by[sid] if x[3] == "memcpy8")
    if sid != dec and len(v) >= steps * .5: w = [max(0, x[0] - api.get(x[5], x[0])) / 1e3 for x in v]; print(f"   other stream {sid}: {len(v) / steps:.2f} same-GPU memcpy per step, {v[0][4]} B, start - API call mean {st.mean(w):.1f} us, max {max(w):.0f}")
