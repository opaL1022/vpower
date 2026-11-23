#!/usr/bin/env python3
"""M7/M7b: pacing vs pause; LT clock dips; NVML clocks_event_reasons during the run and around dips.

usage: analyze_m7.py <results/<job>> <job>
"""
import bisect, csv, os, statistics as st, sys

D, J = sys.argv[1], sys.argv[2]
M = os.path.join(D, f'm7_{J}')
BITS = {0x1: 'idle', 0x2: 'appclk', 0x4: 'swpowercap', 0x8: 'hwslowdown', 0x10: 'syncboost',
        0x20: 'swthermal', 0x40: 'hwthermal', 0x80: 'hwpowerbrake', 0x100: 'displayclk'}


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
bA = {'ffma': T['solo_A_ffma']['A'], 'triad': T['solo_A_triad']['A']}; bB = T['solo_B_gemm']['B']['rate']


def reasons(rows):
    out = {}
    for b, n in BITS.items():
        f = st.mean(1.0 if int(r.get('reasons', 0)) & b else 0.0 for r in rows) if rows else 0
        if f > 0.005 and n != 'idle':
            out[n] = round(f, 2)
    return out


print(f"{'phase':12} {'A p50%':>7} {'A p99%':>7} {'B thr%':>7} {'dips':>5} {'minMHz':>6} {'W':>4} {'NVMLMHz':>7} {'budget':>6} {'pace':>5}  reasons(run) | reasons(at dips)")
for ph in ['none', 's2_400', 's2p_400_r1', 's2p_400_r2', 's2_250', 's2p_250', 'fb', 'fbp', 'triad_none', 'triad_fb', 'triad_fbp']:
    if ph not in T or 'A' not in T[ph]:
        continue
    a, b = T[ph]['A'], T[ph]['B']; a0 = bA[a['k']]
    lat = rd(os.path.join(M, ph + '.A.lat'))
    rows = [r for r in rd(os.path.join(M, ph + '.csv')) if 'reasons' in r]
    act = [r for r in rows if 1.5 < r['t'] < 6]
    dips = [r for r in lat if 0 < r.get('k_mhz', 0) < 1500] if a['k'] == 'ffma' else []
    mn = min((r['k_mhz'] for r in lat if r.get('k_mhz', 0) > 0), default=0)
    ab = [r['abs'] for r in rows]
    near = [rows[min(max(bisect.bisect_left(ab, d['abs']) - 1, 0), len(rows) - 1)] for d in dips]
    print(f"{ph:12} {(a['p50']/a0['p50']-1)*100:7.1f} {(a['p99']/a0['p99']-1)*100:7.1f} {(b['rate']/bB-1)*100:7.1f} {len(dips):5} {mn:6.0f} "
          f"{st.mean(r['W'] for r in act):4.0f} {st.mean(r['MHz'] for r in act):7.0f} {st.mean(r['budget'] for r in act):6.0f} "
          f"{st.mean(r['pace_us'] for r in act):5.0f}  {reasons(act)} | {reasons(near)}")
