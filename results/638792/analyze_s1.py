#!/usr/bin/env python3
"""S1 attribution analysis for an M4 run directory (vp_ctl time series per phase).

Model (ours): dynamic energy of a tenant = launches x J_per_launch(kernel), J_per_launch measured solo
(energy above idle / launches). In a concurrent phase, the measured dynamic energy is split in proportion
to each tenant's predicted energy (Power-Containers-style recalibration to the measured total).
Baseline: split dynamic energy by SM share (MIG/IBM-style slice proportion).

usage: analyze_s1.py <m4_dir>
"""
import csv, sys, os

SMS = {'A': 32, 'B': 48}
SOLO = {'A': 'soloA', 'B_gemm': 'soloB_gemm', 'B_hmma': 'soloB_hmma', 'B_triad': 'soloB_triad'}
PAIRS = {'gemm': 'AB_gemm', 'hmma': 'AB_hmma', 'triad': 'AB_triad'}


def load(d, name):
    with open(os.path.join(d, name + '.csv')) as f:
        return [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]


def window(rows, tenants):
    """Rows where every listed tenant is launching (launch counter moved since the previous row), trimmed 0.5 s."""
    act = []
    for i in range(1, len(rows)):
        if all(rows[i][f'{t}_launches'] > rows[i - 1][f'{t}_launches'] for t in tenants):
            act.append(i)
    if not act:
        return None
    t0, t1 = rows[act[0]]['t'] + 0.5, rows[act[-1]]['t'] - 0.5
    sel = [r for r in rows if t0 <= r['t'] <= t1]
    return sel


def stats(sel, tenants):
    T = sel[-1]['t'] - sel[0]['t']
    E = (sel[-1]['E_mJ'] - sel[0]['E_mJ']) / 1000.0
    L = {t: sel[-1][f'{t}_launches'] - sel[0][f'{t}_launches'] for t in tenants}
    W = sum(r['W'] for r in sel) / len(sel)
    cap = sum(r['capped'] for r in sel) / len(sel)
    eff = {t: sum(r[f'{t}_eff'] for r in sel) / len(sel) for t in tenants}
    return T, E, L, W, cap, eff


def main(d):
    idle = load(d, 'idle')
    p_idle = sum(r['W'] for r in idle[20:]) / len(idle[20:])
    print(f'P_idle = {p_idle:.1f} W')
    J = {}
    print('\nsolo: kernel energy per launch (above idle)')
    for key, ph in SOLO.items():
        t = key[0]
        sel = window(load(d, ph), [t])
        T, E, L, W, cap, eff = stats(sel, [t])
        J[key] = (E - p_idle * T) / L[t]
        print(f'  {key:8} T={T:5.2f}s  W={W:5.1f}  cap={cap:.2f}  launches={L[t]:7.0f}  J/launch={J[key]*1e3:8.3f} mJ  eff={eff[t]:.0f}')
    print('\nconcurrent: prediction and attribution')
    print(f"  {'pair':6} {'meas_dyn':>8} {'pred_dyn':>8} {'err%':>6} | {'A ours':>7} {'A SMshare':>9} {'A solo-equiv':>12} | "
          f"{'A J/l ours':>10} {'A J/l SM':>9} {'A J/l solo':>10} | cap  effA")
    for b, ph in PAIRS.items():
        sel = window(load(d, ph), ['A', 'B'])
        T, E, L, W, cap, eff = stats(sel, ['A', 'B'])
        dyn = E - p_idle * T
        pa, pb = L['A'] * J['A'], L['B'] * J['B_' + b]
        pred = pa + pb
        ours_a = dyn * pa / pred
        sm_a = dyn * SMS['A'] / (SMS['A'] + SMS['B'])
        print(f'  {b:6} {dyn:8.1f} {pred:8.1f} {(pred/dyn-1)*100:6.1f} | {ours_a:7.1f} {sm_a:9.1f} {pa:12.1f} | '
              f"{ours_a/L['A']*1e3:10.3f} {sm_a/L['A']*1e3:9.3f} {J['A']*1e3:10.3f} | {cap:.2f} {eff['A']:.0f}")


if __name__ == '__main__':
    main(sys.argv[1])
