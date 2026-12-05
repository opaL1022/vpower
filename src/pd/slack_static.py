"""Static check of the slack-balance idea S (12-05 night): from a pyhook45 window log, per rate and committed rung, the in-flight
slacks s_p = 1 - (queue-head wait + solo prefill TTFT) / SLO_TTFT and s_d = 1 - (mean decode gap in the window) / SLO_TPOT
(raw[0] is already gap / SLO_TPOT). Prints mean / p10 of each and the share of windows where s_p < s_d (S would move toward Y).
Windows with no decode gap (decode idle) are skipped for s_d. No counterfactual: the state is the one at the committed rung.
usage: python3 slack_static.py <bwa.jsonl> <pk.out> <solo.json> <SLO_TTFT ms>"""
import json, sys, collections, statistics as st
L = ['Y1', 'Y2', 'Y4', 'pmoe', 'pm85', 'pm70', 'pm55', 'pm40', 'pm@40']
f, pk, solo, slo = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
j = json.load(open(solo)); Ps = st.median([t for t in j['ttfts'] if t]) * 1e3
W = [json.loads(x) for x in open(f)]
ends = []
for l in open(pk, errors='ignore'):
    if 'rc=0' in l:
        p = l.split(); nm = p[0][p[0].rfind('.r') + 1:] if '.r' in p[0] else p[0].split('.')[-1]
        h, m, s = map(int, p[2].split(':')); ends.append((nm, h * 3600 + m * 60 + s))
off = ends[-1][1] + 3 - W[-1]['t']; prev = ends[0][1]
def q(v, p): v = sorted(v); return v[int(p * (len(v) - 1))] if v else float('nan')
print(f"solo prefill TTFT {Ps:.0f} ms, SLO_TTFT {slo:.0f} ms")
for nm, e in ends:
    sel = [w for w in W if prev <= w['t'] + off < e and w.get('x')]; prev = e
    if not sel: continue
    by = collections.defaultdict(list)
    for w in sel:
        g = (w.get('raw') or [None])[0]
        if g is None: continue
        sp = 1 - (w['head'] + Ps) / slo; sd = 1 - g
        by[L[len(L) - 1 - w['x']['i']]].append((sp, sd))
    out = []
    for rg, v in sorted(by.items(), key=lambda kv: L.index(kv[0])):
        sp = [a for a, _ in v]; sd = [b for _, b in v]
        out.append(f"{rg}(n{len(v)}): s_p {st.mean(sp):+.2f}/p10 {q(sp, .1):+.2f}  s_d {st.mean(sd):+.2f}/p10 {q(sd, .1):+.2f}  P(s_p<s_d) {sum(a < b for a, b in v) / len(v):.2f}")
    print(f"{nm:6s} " + " | ".join(out))
