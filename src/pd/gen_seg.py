"""0-SU: per rate segment of one M2 arm -- committed-rung share (window log) in the first / second half of the segment, and v1
attainment (scorer SLO: TTFT <= 7.5 TTFT_solo(L), TPOT <= 7.5 T_iter of the reference solo) over all / the second half of the
segment's requests (arrival order). For the generalization test (stationary segments, steps up and down).
usage: python3 gen_seg.py <bwa.jsonl> <pk.out> <arm json prefix> <ref solo json>"""
import json, sys, bisect, statistics as st, collections
f, pk, pre, refp = sys.argv[1:5]
def pct(v, q):
    v = sorted(v); return v[min(len(v) - 1, int(q * len(v)))]
r = json.load(open(refp)); TP = pct([sum(l) / len(l) for l in r['itls'] if l], .5) * 1e3
pairs = sorted((il, t * 1e3) for il, t in zip(r['input_lens'], r['ttfts']) if t); xs = sorted(set(p[0] for p in pairs))
ys = [st.median([t for il, t in pairs if il == L]) for L in xs]
def slo(L):
    i = bisect.bisect_left(xs, L)
    if i <= 0: return 7.5 * ys[0]
    if i >= len(xs): return 7.5 * ys[-1]
    return 7.5 * (ys[i - 1] + (ys[i] - ys[i - 1]) * (L - xs[i - 1]) / (xs[i] - xs[i - 1]))
import os
W = [json.loads(x) for x in open(f)] if os.path.exists(f) else []   # fixed arms have no window log
ends = []
for l in open(pk, errors='ignore'):
    if 'rc=0' in l:
        p = l.split(); k = p[0].rfind('.r'); nm = p[0][k + 1:] if k >= 0 else p[0].split('.')[-1]
        h, m, s = map(int, p[2].split(':')); ends.append((nm, h * 3600 + m * 60 + s))
off = (ends[-1][1] + 3 - W[-1]['t']) if W else 0; prev = ends[0][1]
def share(ws):
    if not W: return '-'
    c = collections.Counter(w['rung'] for w in ws); n = sum(c.values()) or 1
    return ' '.join(f"{k}:{100 * v // n}" for k, v in c.most_common())
print("segment | rung share 1st half | 2nd half | v1 all | v1 2nd half | n")
for nm, e in ends:
    sel = [w for w in W if prev <= w['t'] + off < e]; mid = prev + (e - prev) / 2; p0 = prev; prev = e
    if nm in ('warm', 'solo'): continue
    try: j = json.load(open(f"{pre}.{nm}.json"))
    except Exception: continue
    ok = [t * 1e3 <= slo(L) and sum(l) / len(l) * 1e3 <= 7.5 * TP for L, t, l in zip(j['input_lens'], j['ttfts'], j['itls']) if t and l]
    h = ok[len(ok) // 2:]
    print(f"{nm:6s} | {share([w for w in sel if w['t'] + off < mid])} | {share([w for w in sel if w['t'] + off >= mid])} | "
          f"{sum(ok) / len(ok):.3f} | {sum(h) / len(h):.3f} | {len(ok)}")
