"""0-SU: each M2 decision block recounted on the client side over the same requests. The population is cleared at the SLO load
(pyhook45 12-06) and grows by one per finished request (x.np in the window log, < 4000 cap), so a decision at np = m used the
requests m-500 .. m-1 after the solo phase (the population is also cleared on every move -- X5, local to the committed
point -- so the cumulative index = the sizes at each drop added up + the current size); the client side takes those indices from the post-solo rate JSONs concatenated in run
order (arrival order; completion order differs only at the edges). Client TTFT misses are counted at the scorer's SLO(L) and at
SLO(L) + delta (delta = a constant TTFT offset, e.g. the solo client-vs-controller gap).
usage: python3 xd_aligned.py <bwa.jsonl> <pk.out> <arm json prefix> <ref solo json> <delta ms>"""
import json, sys, bisect, statistics as st
f, pk, pre, refp, dl = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], float(sys.argv[5])
def pct(v, q):
    v = sorted(v); return v[min(len(v) - 1, int(q * len(v)))]
r = json.load(open(refp)); TP = pct([sum(l) / len(l) for l in r['itls'] if l], .5) * 1e3
pairs = sorted((il, t * 1e3) for il, t in zip(r['input_lens'], r['ttfts']) if t); xs = sorted(set(p[0] for p in pairs))
ys = [st.median([t for il, t in pairs if il == L]) for L in xs]
def ts(L):
    i = bisect.bisect_left(xs, L)
    if i <= 0: return 7.5 * ys[0]
    if i >= len(xs): return 7.5 * ys[-1]
    return 7.5 * (ys[i - 1] + (ys[i] - ys[i - 1]) * (L - xs[i - 1]) / (xs[i] - xs[i - 1]))
names = []
for l in open(pk, errors='ignore'):
    if 'rc=0' in l:
        p = l.split()[0]; k = p.rfind('.r'); nm = p[k + 1:] if k >= 0 else p.split('.')[-1]
        if nm not in ('warm', 'solo'): names.append(nm)
C = []
for nm in names:
    j = json.load(open(f"{pre}.{nm}.json"))
    C += [(nm, L, t * 1e3, sum(l) / len(l) * 1e3) for L, t, l in zip(j['input_lens'], j['ttfts'], j['itls']) if t and l and len(l) > 0]
W = [json.loads(x) for x in open(f)]
print(f"client requests after solo: {len(C)}; delta {dl} ms")
print("phase(s) of the block | ctrl a/b/c | client a/b/c @SLO(L) | client a @SLO(L)+delta")
off = 0; prev = 0
for w in W:
    n_ = (w.get('x') or {}).get('np')
    if n_ is not None:
        if n_ < prev: off += prev
        prev = n_
    for d in (w.get('xd') or []):
        m = None if n_ is None else off + n_
        if m is None or n_ >= 4000 or m < 500: print(f"  np {m}: skipped ({d['r']} a/b/c {d.get('a')}/{d.get('b')}/{d.get('c')})"); continue
        B = C[m - 500:m]
        ca = sum(t > ts(L) and v <= 7.5 * TP for _, L, t, v in B); cb = sum(t <= ts(L) and v > 7.5 * TP for _, L, t, v in B)
        cc = sum(t > ts(L) and v > 7.5 * TP for _, L, t, v in B); cad = sum(t > ts(L) + dl and v <= 7.5 * TP for _, L, t, v in B)
        ph = sorted(set(x[0] for x in B), key=lambda s: names.index(s))
        print(f"{'+'.join(ph):12s} {d['r']:6s} | {d.get('a')}/{d.get('b')}/{d.get('c')} | {ca}/{cb}/{cc} | {cad}")
