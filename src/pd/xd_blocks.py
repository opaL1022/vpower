"""0-SU: per decision block of the M2 controller (xd records in <arm>.bwa.jsonl): the rate phase it falls in, seconds since the
previous decision (block length incl. dwell), its a / b / c counts, next to the client's misses per 500 requests of that phase
under the scorer's v1 per-length SLO (TTFT <= 7.5 TTFT_solo(L), TPOT <= 7.5 T_iter of the reference solo).
usage: python3 xd_blocks.py <bwa.jsonl> <pk.out> <arm json prefix> <ref solo json>"""
import json, sys, bisect, statistics as st
f, pk, pre, refp = sys.argv[1:5]
def pct(v, q):
    v = sorted(v); return v[min(len(v) - 1, int(q * len(v)))]
r = json.load(open(refp)); TP = pct([sum(l) / len(l) for l in r['itls'] if l], .5) * 1e3
pairs = sorted((il, t * 1e3) for il, t in zip(r['input_lens'], r['ttfts']) if t); xs = sorted(set(p[0] for p in pairs))
ys = [st.median([t for il, t in pairs if il == L]) for L in xs]
def ts(L):
    i = bisect.bisect_left(xs, L)
    if i <= 0: return ys[0]
    if i >= len(xs): return ys[-1]
    return ys[i - 1] + (ys[i] - ys[i - 1]) * (L - xs[i - 1]) / (xs[i] - xs[i - 1])
W = [json.loads(x) for x in open(f)]
ends = []
for l in open(pk, errors='ignore'):
    if 'rc=0' in l:
        p = l.split(); k = p[0].rfind('.r'); nm = p[0][k + 1:] if k >= 0 else p[0].split('.')[-1]
        h, m, s = map(int, p[2].split(':')); ends.append((nm, h * 3600 + m * 60 + s))
off = ends[-1][1] + 3 - W[-1]['t']
def phase(t):
    for nm, e in ends:
        if t + off < e: return nm
    return 'end'
cl = {}
for nm, _ in ends:
    try: j = json.load(open(f"{pre}.{nm}.json"))
    except Exception: continue
    q = [(L, t * 1e3, sum(l) / len(l) * 1e3) for L, t, l in zip(j['input_lens'], j['ttfts'], j['itls']) if t and l]
    a = sum(t > 7.5 * ts(L) and v <= 7.5 * TP for L, t, v in q); b = sum(t <= 7.5 * ts(L) and v > 7.5 * TP for L, t, v in q)
    c = sum(t > 7.5 * ts(L) and v > 7.5 * TP for L, t, v in q); n = len(q)
    cl[nm] = (round(a * 500 / n, 1), round(b * 500 / n, 1), round(c * 500 / n, 1), n)
print(f"ref TPOT_solo {TP:.2f} ms; client a/b/c per 500 under the per-length SLO, per phase: " + "; ".join(f"{k} {v[0]}/{v[1]}/{v[2]}" for k, v in cl.items()))
tp = None
for w in W:
    for d in (w.get('xd') or []):
        ph = phase(w['t']); dt = '' if tp is None else f"{w['t'] - tp:6.0f} s"; tp = w['t']
        print(f"{ph:6s} {dt:>8s} {d['r']:6s} i{d.get('i')} d{d.get('d')} a/b/c {d.get('a')}/{d.get('b')}/{d.get('c')}  | client/500 {cl.get(ph, ('-',))[:3]}")
