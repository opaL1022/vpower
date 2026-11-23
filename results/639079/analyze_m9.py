#!/usr/bin/env python3
"""M9 analysis. A: policy vs temperature (shuffled rounds). B: same-GPU PD microbench, GPC-aligned vs interleaved.

usage: analyze_m9.py <results/<job>> <job>
"""
import csv, os, statistics as st, sys
from collections import defaultdict

D, J = sys.argv[1], sys.argv[2]
M = os.path.join(D, f'm9_{J}')
BITS = {0x4: 'swpowercap', 0x8: 'hwslowdown', 0x20: 'swthermal', 0x40: 'hwthermal', 0x80: 'hwpowerbrake'}


def rd(p):
    return [{k: float(v) for k, v in r.items() if k is not None and v not in (None, '')} for r in csv.DictReader(open(p))]


T, ph = {}, None
for l in open(os.path.join(D, 'job.out')).read().splitlines():
    if l.startswith('== node'):
        print(l)
    if l.startswith('-- '):
        ph = l[3:].strip(); T[ph] = {}
    elif l.startswith('TENANT,') and ph:
        p = l.split(','); T[ph][p[1]] = dict(k=p[2], p50=float(p[6]), p99=float(p[7]), rate=float(p[8]))


def ctl(ph):
    rows = [r for r in rd(os.path.join(M, ph + '.csv')) if 'tempC' in r and 1.5 < r['t'] < 6.0]
    rs = {n: st.mean(1.0 if int(r['reasons']) & b else 0.0 for r in rows) for b, n in BITS.items()}
    return st.mean(r['W'] for r in rows), st.mean(r['tempC'] for r in rows), {k: round(v, 2) for k, v in rs.items() if v > 0.005}


print('\n== A: policy vs temperature (in run order)')
print(f"{'phase':14} {'A p50':>7} {'A p99':>7} {'B it/s':>7} {'dips':>5} {'minMHz':>6} {'W':>4} {'temp':>5}  reasons")
agg = defaultdict(list)
for ph in [p for p in T if p.startswith('A_')]:
    a, b = T[ph].get('A'), T[ph].get('B')
    if not a or not b:
        print(ph, 'missing tenant'); continue
    lat = rd(os.path.join(M, ph + '.A.lat'))
    dips = sum(1 for r in lat if 0 < r.get('k_mhz', 0) < 1500)
    mn = min((r['k_mhz'] for r in lat if r.get('k_mhz', 0) > 0), default=0)
    W, tc, rs = ctl(ph)
    print(f"{ph:14} {a['p50']:7.4f} {a['p99']:7.4f} {b['rate']:7.1f} {dips:5} {mn:6.0f} {W:4.0f} {tc:5.1f}  {rs}")
    agg[ph[2:].rsplit('_r', 1)[0]].append((a['p50'], a['p99'], b['rate'], dips, tc))
print('  mean by policy:')
for pol, v in agg.items():
    print(f"   {pol:8} A p50={st.mean(x[0] for x in v):.4f} p99={st.mean(x[1] for x in v):.4f} B={st.mean(x[2] for x in v):.1f} "
          f"dips={st.mean(x[3] for x in v):.1f} temp={st.mean(x[4] for x in v):.1f}")

print('\n== B: same-GPU PD (decode GEMV on 32 SMs, prefill GEMM on 80 SMs)')
R = defaultdict(list)
for ph in [p for p in T if p.startswith('B_')]:
    _, g, rest = ph.split('_', 2)
    base = rest.rsplit('_r', 1)[0]
    W, tc, rs = ctl(ph)
    R[(g, base)].append((T[ph], W, tc, rs))
for g in ['gemv32', 'gemv128']:
    def m(base, t, f):
        v = [x[0][t][f] for x in R[(g, base)] if t in x[0]]
        return st.mean(v) if v else float('nan')
    print(f"  {g}:")
    for pl in ['al', 'il']:
        d0p50, d0p99 = m(f'soloD_{pl}', 'A', 'p50'), m(f'soloD_{pl}', 'A', 'p99')
        d1p50, d1p99 = m(f'co_{pl}', 'A', 'p50'), m(f'co_{pl}', 'A', 'p99')
        p0, p1 = m(f'soloP_{pl}', 'B', 'rate'), m(f'co_{pl}', 'B', 'rate')
        co = R[(g, f'co_{pl}')]
        W = st.mean(x[1] for x in co); tc = st.mean(x[2] for x in co)
        print(f"    {'aligned' if pl == 'al' else 'interleaved':11} decode p50 {d0p50:.4f}->{d1p50:.4f} ({(d1p50/d0p50-1)*100:+.1f}%)  "
              f"p99 {d0p99:.4f}->{d1p99:.4f} ({(d1p99/d0p99-1)*100:+.1f}%)  prefill {p0:.1f}->{p1:.1f} it/s ({(p1/p0-1)*100:+.1f}%)  "
              f"co W={W:.0f} temp={tc:.1f} reasons={co[0][3]}")
