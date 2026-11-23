#!/usr/bin/env python3
"""M10: per-GPC bandwidth ceiling (same SMs, different #GPCs) and HBM temperature vs sw thermal onset.

usage: analyze_m10.py <results/<job>> <job>
"""
import csv, os, statistics as st, sys
from collections import defaultdict

D, J = sys.argv[1], sys.argv[2]
M = os.path.join(D, f'm10_{J}')
BYTES = {'triad': 3 * (512 << 20), 'gemv32': 8192 * 8192 * 2 + 2 * 8192 * 32 * 2}
GPCS = {'g8_1h': (8, 1), 'g16_1g': (16, 1), 'g16_2h': (16, 2), 'g32_2g': (32, 2), 'g32_4h': (32, 4), 'g48_3g': (48, 3),
        'g48_6h': (48, 6), 'g64_4g': (64, 4), 'g64_8h': (64, 8), 'full': (132, 8)}

T, ph = {}, None
for l in open(os.path.join(D, 'job.out')).read().splitlines():
    if l.startswith('== node'):
        print(l)
    if l.startswith('-- '):
        ph = l[3:].strip(); T[ph] = {}
    elif l.startswith('TENANT,') and ph:
        p = l.split(','); T[ph][p[1]] = dict(k=p[2], sms=int(p[3]), p50=float(p[6]))

R = defaultdict(list)
for ph, v in T.items():
    if ph.startswith('BW_') and 'A' in v:
        _, k, rest = ph.split('_', 2)
        R[(k, rest.rsplit('_r', 1)[0])].append(v['A']['p50'])
for k in ['triad', 'gemv32']:
    print(f'\n{k}:  config   SMs GPCs   p50_ms   TB/s   TB/s/GPC  TB/s/SM(GB)  spread%')
    for c, (sms, g) in GPCS.items():
        v = R.get((k, c))
        if not v:
            print(f'   {c:8} missing'); continue
        p = st.mean(v); bw = BYTES[k] / p / 1e9  # bytes / ms -> TB/s = B / (ms*1e-3) / 1e12
        print(f'   {c:8} {sms:4} {g:4}  {p:8.4f} {bw:6.2f}   {bw/g:7.2f}    {bw/sms*1e3:8.1f}   {(max(v)-min(v))/p*100:6.1f}')


def rd(p):
    return [{k: float(v) for k, v in r.items() if k is not None and v not in (None, '')} for r in csv.DictReader(open(p))]


print('\nHEAT / COOL: temperature vs sw thermal (1 s bins)')
for ph in ['HEAT', 'COOL']:
    rows = [r for r in rd(os.path.join(M, ph + '.csv')) if 'memC' in r]
    b = defaultdict(list)
    for r in rows:
        b[int(r['t'])].append(r)
    print(f'  {ph}: t  W    MHz  gpuC memC swthermal hwthermal swpowercap')
    for t in sorted(b):
        rr = b[t]
        f = lambda bit: st.mean(1.0 if int(x['reasons']) & bit else 0.0 for x in rr)
        print(f"    {t:3} {st.mean(x['W'] for x in rr):4.0f} {st.mean(x['MHz'] for x in rr):5.0f} {st.mean(x['tempC'] for x in rr):5.1f} "
              f"{st.mean(x['memC'] for x in rr):5.1f}   {f(0x20):.2f}      {f(0x40):.2f}      {f(0x4):.2f}")
