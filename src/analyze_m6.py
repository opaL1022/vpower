#!/usr/bin/env python3
"""M6 analysis: (1) feedback controller, (2) p99 outliers vs gate transitions, (3) S1 with shared active baseline.

usage: analyze_m6.py <results/<job>> <job>
"""
import bisect, csv, os, statistics as st, sys

D, J = sys.argv[1], sys.argv[2]
M = os.path.join(D, f'm6_{J}')
txt = open(os.path.join(D, 'job.out')).read().splitlines()


def tenants():
    out, ph = {}, None
    for l in txt:
        if l.startswith('-- '):
            ph = l[3:].strip(); out[ph] = {}
        elif l.startswith('TENANT,') and ph:
            p = l.split(','); out[ph][p[1]] = dict(kind=p[2], it=int(p[4]), p50=float(p[6]), p99=float(p[7]), rate=float(p[8]))
        elif l.startswith('CTLPOL') and ph:
            out[ph]['pol'] = dict(kv.split('=') for kv in l.split(',')[2:])
    return out


def ts(name):
    with open(os.path.join(M, name + '.csv')) as f:
        return [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]


T = tenants()

# ---------------------------------------------------------------- (1) controller
print('== (1) controller: A latency vs solo, B throughput vs solo')
base = {'ffma': T['solo_A_ffma']['A'], 'triad': T['solo_A_triad']['A']}
bsolo = {'gemm': T['solo_B_gemm']['B']['rate'], 'triad': T['solo_B_triad']['B']['rate'], 'hmma': T['solo_B_hmma']['B']['rate']}
print(f"  {'phase':18} {'A p50%':>7} {'A p99%':>7} {'B thr%':>7} {'budget_mean':>11} {'paused_s':>8}")
for ph in ['AB_ffma_gemm', 'p99_s2_400_r1', 'p99_s2_400_r2', 'p99_s2_250', 'fb_ffma_gemm', 'triad_none', 'fb_triad_gemm',
           'triad_triad_none', 'fb_triad_triad']:
    if ph not in T or 'A' not in T[ph]:
        continue
    a, b = T[ph]['A'], T[ph]['B']; a0 = base[a['kind']]
    pol = T[ph].get('pol', {})
    print(f"  {ph:18} {(a['p50']/a0['p50']-1)*100:7.1f} {(a['p99']/a0['p99']-1)*100:7.1f} {(b['rate']/bsolo[b['kind']]-1)*100:7.1f} "
          f"{pol.get('budget_mean', '-'):>11} {pol.get('paused_s', '-'):>8}")

# ---------------------------------------------------------------- (2) p99 outliers
print('\n== (2) A latency outliers (> 1.3 x median) and what the controller was doing')
for ph in ['AB_ffma_gemm', 'p99_s2_400_r1', 'p99_s2_400_r2', 'p99_s2_250']:
    p = os.path.join(M, f'{ph}.A.lat')
    if not os.path.exists(p):
        continue
    recs = list(csv.DictReader(open(p)))
    lat = [(float(r['abs']), float(r['lat_ms'])) for r in recs]
    if 'krun0_ms' in recs[0]:
        med_l = st.median(float(r['lat_ms']) for r in recs)
        o = [r for r in recs if float(r['lat_ms']) > 1.3 * med_l]
        nrm = [r for r in recs if float(r['lat_ms']) <= 1.3 * med_l]
        f = lambda rs, k: st.mean(float(r[k]) for r in rs) if rs else 0
        print(f"    {ph}: normal iters krun0={f(nrm,'krun0_ms'):.3f} gap={f(nrm,'gap_ms'):.3f} | outliers krun0={f(o,'krun0_ms'):.3f} gap={f(o,'gap_ms'):.3f} lat={f(o,'lat_ms'):.3f}")
    rows = ts(ph); ab = [r['abs'] for r in rows]
    med = st.median(l for _, l in lat)
    out = [(t, l) for t, l in lat if l > 1.3 * med]
    # gate falling edges (B resumes)
    edges = [rows[i]['abs'] for i in range(1, len(rows)) if rows[i - 1]['gate'] == 1 and rows[i]['gate'] == 0]
    near = 0
    for t, l in out:
        k = bisect.bisect_left(edges, t - l / 1000.0 - 0.006)
        if k < len(edges) and edges[k] <= t + 0.001:
            near += 1
    # power / clock at outlier times vs overall
    def at(t):
        i = min(max(bisect.bisect_left(ab, t) - 1, 0), len(rows) - 1); return rows[i]
    wo = st.mean(at(t)['W'] for t, _ in out) if out else 0
    mo = st.mean(at(t)['MHz'] for t, _ in out) if out else 0
    eo = st.mean(at(t)['A_eff'] for t, _ in out) if out else 0
    print(f"  {ph:15} median={med:.3f} ms  outliers={len(out)}/{len(lat)}  max={max(l for _, l in lat):.3f}  "
          f"gate-edges={len(edges)}  outliers within [-6ms,+1ms] of a B-resume edge={near}  "
          f"at outliers: W={wo:.0f} NVML={mo:.0f} A_eff={eo:.0f}")

# ---------------------------------------------------------------- (3) S1 with active baseline
print('\n== (3) S1 attribution with the shared active baseline')


def window(rows, tl):
    act = [i for i in range(1, len(rows)) if all(rows[i][f'{t}_launches'] > rows[i - 1][f'{t}_launches'] for t in tl)]
    t0, t1 = rows[act[0]]['t'] + 0.5, rows[act[-1]]['t'] - 0.5
    return [r for r in rows if t0 <= r['t'] <= t1]


def stat(name, tl):
    s = window(ts(name), tl)
    Tw = s[-1]['t'] - s[0]['t']; E = (s[-1]['E_mJ'] - s[0]['E_mJ']) / 1000
    return Tw, E, {t: s[-1][f'{t}_launches'] - s[0][f'{t}_launches'] for t in tl}


idle = ts('idle'); p_idle = st.mean(r['W'] for r in idle[40:])
pw = {}
for nm, t in [('base_A_sleep', 'A'), ('base_B_sleep', 'B')]:
    Tw, E, L = stat(nm, [t]); pw[nm] = E / Tw
p_base = st.mean(pw.values()) - p_idle
print(f'  P_idle={p_idle:.1f} W  active(sleep A)={pw["base_A_sleep"]:.1f}  active(sleep B)={pw["base_B_sleep"]:.1f}  => shared base={p_base:.1f} W')
J1, J2 = {}, {}
for key, nm, t in [('A', 'solo_A_ffma', 'A'), ('gemm', 'solo_B_gemm', 'B'), ('hmma', 'solo_B_hmma', 'B'), ('triad', 'solo_B_triad', 'B')]:
    Tw, E, L = stat(nm, [t])
    J1[key] = (E - p_idle * Tw) / L[t]; J2[key] = (E - (p_idle + p_base) * Tw) / L[t]
print(f"  {'pair':6} {'pred v1 err%':>12} {'pred v2 err%':>12} | {'A J/l v1':>9} {'A J/l v2':>9} {'A solo v1':>9} {'A solo v2':>9}")
for b in ['gemm', 'hmma', 'triad']:
    Tw, E, L = stat(f'AB_ffma_{b}', ['A', 'B'])
    d1 = E - p_idle * Tw; d2 = E - (p_idle + p_base) * Tw
    p1 = L['A'] * J1['A'] + L['B'] * J1[b]; p2 = L['A'] * J2['A'] + L['B'] * J2[b]
    a1 = d1 * L['A'] * J1['A'] / p1 / L['A']; a2 = d2 * L['A'] * J2['A'] / p2 / L['A']
    print(f"  {b:6} {(p1/d1-1)*100:12.1f} {(p2/d2-1)*100:12.1f} | {a1*1e3:9.2f} {a2*1e3:9.2f} {J1['A']*1e3:9.2f} {J2['A']*1e3:9.2f}")
