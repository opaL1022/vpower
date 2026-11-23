#!/usr/bin/env python3
"""S1 full energy bill per tenant: idle + shared active baseline + dynamic, under different baseline-sharing rules.

Bill_i = dyn_i (model v2: launches x solo J/launch above idle+base, scaled to the measured dynamic total)
       + share_i x base x T          (rule: equal among active tenants | active-time weighted | SM share)
Idle power is the machine's, not a tenant's: reported separately (a provider could also spread it).

usage: analyze_base.py <results/<job>> <job> <m6|m7>
"""
import csv, os, statistics as st, sys

D, J, tag = sys.argv[1], sys.argv[2], sys.argv[3]
M = os.path.join(D, f'{tag}_{J}')
SMS = {'A': 32, 'B': 48}


def ts(name):
    with open(os.path.join(M, name + '.csv')) as f:
        return [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]


def active_frac(rows, t):
    mv = [rows[i][f'{t}_launches'] > rows[i - 1][f'{t}_launches'] for i in range(1, len(rows))]
    return sum(mv) / len(mv)


def window(rows, tl):
    act = [i for i in range(1, len(rows)) if all(rows[i][f'{t}_launches'] > rows[i - 1][f'{t}_launches'] for t in tl)]
    t0, t1 = rows[act[0]]['t'] + 0.5, rows[act[-1]]['t'] - 0.5
    return [r for r in rows if t0 <= r['t'] <= t1]


def stat(name, tl):
    s = window(ts(name), tl)
    Tw = s[-1]['t'] - s[0]['t']; E = (s[-1]['E_mJ'] - s[0]['E_mJ']) / 1000
    return Tw, E, {t: s[-1][f'{t}_launches'] - s[0][f'{t}_launches'] for t in tl}, s


p_idle = st.mean(r['W'] for r in ts('idle')[40:])
pw = [stat(n, [t])[1] / stat(n, [t])[0] for n, t in [('base_A_sleep', 'A'), ('base_B_sleep', 'B')]]
base = st.mean(pw) - p_idle
Jv = {}
for key, nm, t in [('A', 'solo_A_ffma', 'A'), ('gemm', 'solo_B_gemm', 'B'), ('hmma', 'solo_B_hmma', 'B'), ('triad', 'solo_B_triad', 'B')]:
    Tw, E, L, _ = stat(nm, [t]); Jv[key] = (E - (p_idle + base) * Tw) / L[t]
print(f'P_idle={p_idle:.1f} W  shared base={base:.1f} W')
print(f'A alone pays per launch: dyn {Jv["A"]*1e3:.1f} mJ + full base -> see solo row\n')
print(f"{'pair':6} {'rule':12} {'A bill J':>9} {'B bill J':>9} {'A mJ/launch':>11} {'A solo mJ/launch':>16} {'idle J':>7}")
TwA, EA, LA, _ = stat('solo_A_ffma', ['A'])
solo_full = (EA - p_idle * TwA) / LA['A']
for b in ['gemm', 'hmma', 'triad']:
    Tw, E, L, sel = stat(f'AB_ffma_{b}', ['A', 'B'])
    dyn = E - (p_idle + base) * Tw
    pa, pb = L['A'] * Jv['A'], L['B'] * Jv[b]
    da, db = dyn * pa / (pa + pb), dyn * pb / (pa + pb)
    rows = ts(f'AB_ffma_{b}')
    fa, fb = active_frac(rows, 'A'), active_frac(rows, 'B')
    rules = {'equal': (0.5, 0.5), 'active-time': (fa / (fa + fb), fb / (fa + fb)), 'SM share': (32 / 80, 48 / 80)}
    for rn, (sa, sb) in rules.items():
        ba, bb = da + sa * base * Tw, db + sb * base * Tw
        print(f"{b:6} {rn:12} {ba:9.1f} {bb:9.1f} {ba/L['A']*1e3:11.1f} {solo_full*1e3:16.1f} {p_idle*Tw:7.1f}")
