#!/usr/bin/env python3
"""M11: temperature settings, GEMV per-GPC reproduction, decode kernels concentrated vs spread, PD placement.

usage: analyze_m11.py <job.out>
"""
import statistics as st, sys
from collections import defaultdict

BYTES = {'gemv32': 8192 * 8192 * 2, 'attn': 64 * 8 * 4096 * 128 * 2 * 2, 'moe': 32 * 1536 * 4096 * 2}
CFG = {'g32_2g': '32 SM / 2 GPC', 'g32_4h': '32 SM / 4 GPC', 'g64_4g': '64 SM / 4 GPC', 'g64_8h': '64 SM / 8 GPC', 'full': '132 SM'}

T, ph = {}, None
for l in open(sys.argv[1]).read().splitlines():
    if l.startswith('== node') or any(x in l for x in ('Target', 'Slowdown', 'Max Operating', 'Shutdown')):
        print('  ' + l)
    if l.startswith('-- '):
        ph = l[3:].strip(); T[ph] = {}
    elif l.startswith('TENANT,') and ph:
        p = l.split(','); T[ph][p[1]] = dict(p50=float(p[6]), p99=float(p[7]), rate=float(p[8]))

R = defaultdict(list)
for ph, v in T.items():
    head, rest = ph.split('_', 1) if ph.startswith('PD_') else ph.rsplit('_', 2)[0].rsplit('_', 1)[0], None
    if ph.startswith('PD_'):
        R[('PD', ph[3:].rsplit('_r', 1)[0])].append(v)
    else:
        name, c = ph.rsplit('_r', 1)[0].split('_', 1)[1].split('_', 1)
        R[(name, c)].append(v)

for k in ['gemv32', 'attn', 'moe']:
    print(f'  {k}:')
    for c in ['g32_2g', 'g32_4h', 'g64_4g', 'g64_8h', 'full']:
        v = [x['A']['p50'] for x in R.get((k, c), []) if 'A' in x]
        if v:
            p = st.mean(v)
            print(f'    {CFG[c]:14} p50={p:.4f} ms  {BYTES[k]/p/1e9:5.2f} TB/s  (n={len(v)}, spread {(max(v)-min(v))/p*100:.1f}%)')


def m(base, t, f):
    v = [x[t][f] for x in R.get(('PD', base), []) if t in x]
    return st.mean(v) if v else float('nan')


print('  PD (decode step = attn + MoE on 64 SMs; prefill GEMM on 68 SMs):')
for pl, nm in [('sp', 'GPC-spread'), ('cc', 'concentrated')]:
    d0, d1 = m(f'soloD_{pl}', 'A', 'p50'), m(f'co_{pl}', 'A', 'p50')
    q0, q1 = m(f'soloD_{pl}', 'A', 'p99'), m(f'co_{pl}', 'A', 'p99')
    p0, p1 = m(f'soloP_{pl}', 'B', 'rate'), m(f'co_{pl}', 'B', 'rate')
    print(f'    {nm:12} decode p50 {d0:.4f} -> {d1:.4f} ms ({(d1/d0-1)*100:+.1f}%)  p99 {q0:.4f} -> {q1:.4f}  '
          f'prefill {p0:.1f} -> {p1:.1f} it/s ({(p1/p0-1)*100:+.1f}%)')
