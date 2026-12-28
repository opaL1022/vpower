"""fa3l4_tref.py -- side check for docs/fa3-l4-prereg.md: single-side rates of the running server (dummy weights) against tref.json (measured with real weights).
Uses only windows of L4.steplog.jsonl where the other side had no work in this window or its neighbours. usage: python3 fa3l4_tref.py L4.steplog.jsonl tref.json"""
import bisect, json, statistics as st, sys
W = [json.loads(l) for l in open(sys.argv[1]) if l.endswith("}\n")]; T = json.load(open(sys.argv[2])); K = sorted((int(k), v) for k, v in T["dec"].items())
def ref(n):
    i = bisect.bisect_left([k for k, _ in K], n)
    if i == 0: return K[0][1]
    if i == len(K): return K[-1][1]
    (a, x), (b, y) = K[i - 1], K[i]; return y if b == n else x + (y - x) * (n - a) / (b - a)
dec, lay = {}, []
for i in range(1, len(W) - 1):
    N = W[i - 1:i + 2]
    if W[i]["d"] and not any(w["l"] for w in N):
        for b, ms in W[i]["d"][1:]: dec.setdefault(b, []).append(ms)
    if W[i]["l"] and not any(w["d"] for w in N): lay += [ms for _, ms in W[i]["l"]]
G = [(1, 1), (2, 4), (5, 8), (9, 16), (17, 32), (33, 64)]; print("decode step alone, ms: batch range | steps | median / table")
for lo, hi in G:
    v = [ms / ref(b) for b, x in dec.items() if lo <= b <= hi for ms in x]
    if len(v) >= 10: print(f"   {lo}-{hi} | {len(v)} | {st.median(v):.3f}")
print(f"prefill layers alone: {len(lay)}, median {st.median(lay):.3f} ms per layer; table 8192: {T['pre']['8192']:.3f}, 16384: {T['pre']['16384']:.3f}")
