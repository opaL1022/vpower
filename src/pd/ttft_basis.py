"""0-SU check of the controller's TTFT basis (12-05 night, (b) 974967): the hook's TTFT starts at SGLang's wait-queue entry
(wait_queue_entry_time), the client's at the HTTP send; the controller's SLO = 7.5 x the client's solo median TTFT.
From the window log, raw[1] x s_ttft = mean hook TTFT of the requests that got their first token in that window (windows with
nttft == 1 give single requests). s_ttft = the pack's env SLO until the SLO file is loaded (after the solo phase), then the file's.
Per phase prints: client TTFT p50 / p90 / p99, hook TTFT p50 / p90 / p99 (single-request windows), delta = client p50 - hook p50,
client misses (> SLO), hook misses estimated over all windows (sum of nttft where the window mean > SLO, single-request windows
exact), and the same with (A) SLO_A = 7.5 x hook solo median, (B) hook TTFT + delta_solo (delta measured in this arm's solo phase).
usage: python3 ttft_basis.py <bwa.jsonl> <pk.out> <arm json prefix> <env SLO_TTFT ms> <file SLO_TTFT ms>"""
import json, sys, glob, statistics as st
f, pk, pre, s_env, s_file = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), float(sys.argv[5])
W = [json.loads(x) for x in open(f)]
ends = []
for l in open(pk, errors='ignore'):
    if 'rc=0' in l:
        p = l.split(); nm = p[0][p[0].rfind('.r') + 1:] if '.r' in p[0] else p[0].split('.')[-1]
        h, m, s = map(int, p[2].split(':')); ends.append((nm, h * 3600 + m * 60 + s))
off = ends[-1][1] + 3 - W[-1]['t']
def q(v, p): v = sorted(v); return v[int(p * (len(v) - 1))] if v else float('nan')
seg = {}; prev = ends[0][1]; solo_end = None
for nm, e in ends:
    seg[nm] = [w for w in W if prev <= w['t'] + off < e]; prev = e
    if nm == 'solo': solo_end = e
def hook_vals(ws):
    one, allw = [], []
    for w in ws:
        r = (w.get('raw') or [None, None])[1]
        if not w.get('nttft') or r is None or w['head'] > 0 and r * 1 == w['head']: continue
        sl = s_env if (solo_end is None or w['t'] + off < solo_end + 6) else s_file
        v = r * sl; allw.append((v, w['nttft']))
        if w['nttft'] == 1: one.append(v)
    return one, allw
def client(nm):
    g = glob.glob(f"{pre}.{nm}.json")
    if not g: return []
    j = json.load(open(g[0])); return [t * 1e3 for t in j['ttfts'] if t]
so, _ = hook_vals(seg.get('solo', [])); cs = client('solo')
d0 = st.median(cs) - st.median(so); SA = 7.5 * st.median(so)
print(f"solo: client p50 {st.median(cs):.1f} ms, hook p50 {st.median(so):.1f} ms (n {len(so)}) -> delta_solo {d0:.1f} ms; SLO {s_file:.0f}, SLO_A = 7.5 x hook solo {SA:.0f}, (B) threshold on hook TTFT {s_file - d0:.0f}")
print("phase | client p50/p90/p99 | hook p50/p90/p99 (1-req windows) | delta p50 | misses: client / hook / A / B (hook est. over all windows)")
for nm, _ in ends:
    if nm in ('solo', 'warm'): continue
    c = client(nm); one, allw = hook_vals(seg[nm])
    if not c or not one: continue
    cm = sum(t > s_file for t in c)
    est = lambda thr: sum(n for v, n in allw if v > thr)
    print(f"{nm:6s} | {q(c, .5):6.1f} {q(c, .9):6.1f} {q(c, .99):6.1f} | {q(one, .5):6.1f} {q(one, .9):6.1f} {q(one, .99):6.1f} | {q(c, .5) - q(one, .5):5.1f} | "
          f"{cm:4d} / {est(s_file):4d} / {est(SA):4d} / {est(s_file - d0):4d}   (n client {len(c)}, hook {sum(n for _, n in allw)})")
