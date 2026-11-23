#!/usr/bin/env python3
"""M13: same-GPU PD with a realistic decode step; GPC-spread vs concentrated placement, experts 0/8/32.

usage: analyze_m13.py <job.out>
"""
import statistics as st, sys
from collections import defaultdict

R, ph = defaultdict(list), None
for l in open(sys.argv[1]).read().splitlines():
    if l.startswith('== node'):
        print(l)
    if l.startswith('-- '):
        ph = l[3:].strip()
    elif l.startswith('TENANT,') and ph:
        p = l.split(','); c, e, r = ph.split('_E')[0], ph.split('_E')[1].split('_')[0], ph.rsplit('_', 1)[1]
        R[(c, e, p[1])].append(dict(p50=float(p[6]), p99=float(p[7]), rate=float(p[8])))


def m(c, e, t, f):
    v = [x[f] for x in R.get((c, e, t), [])]
    return (st.mean(v), (max(v) - min(v)) / st.mean(v) * 100) if v else (float('nan'), 0)


P = {pl: m(f'soloP_{pl}', '0', 'B', 'rate')[0] for pl in ['sp', 'cc']}
print(f"prefill solo: spread {P['sp']:.1f} it/s, concentrated {P['cc']:.1f} it/s")
print(f"{'E':>3} {'placement':12} {'dec solo p50':>12} {'dec co p50':>11} {'co/solo':>8} {'dec co p99':>10} {'prefill co':>10} {'pre co/solo':>11}")
for e in ['0', '8', '32']:
    for pl, nm in [('sp', 'GPC-spread'), ('cc', 'concentr.')]:
        d0, s0 = m(f'soloD_{pl}', e, 'A', 'p50'); d1, s1 = m(f'co_{pl}', e, 'A', 'p50')
        q1, _ = m(f'co_{pl}', e, 'A', 'p99'); p1, _ = m(f'co_{pl}', e, 'B', 'rate')
        print(f"{e:>3} {nm:12} {d0:9.4f}±{s0:3.1f}% {d1:8.4f}±{s1:3.1f}% {(d1/d0-1)*100:+7.1f}% {q1:10.4f} {p1:10.1f} {(p1/P[pl]-1)*100:+10.1f}%")
    ds, dc = m('soloD_sp', e, 'A', 'p50')[0], m('soloD_cc', e, 'A', 'p50')[0]
    cs, cc = m('co_sp', e, 'A', 'p50')[0], m('co_cc', e, 'A', 'p50')[0]
    print(f"    => spread vs concentrated decode step: solo {(ds/dc-1)*100:+.1f}%, co-located {(cs/cc-1)*100:+.1f}%")
