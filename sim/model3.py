#!/usr/bin/env python3
"""Interference v3 (PREREG3): idle is a fixed gap per iteration; busy fraction and pressure are solved together.
Each tenant: (kernel name, clock MHz, gap ms). Same function serves shared clock and, by extrapolation, per-partition clocks."""
from model2 import load, Interference
ALPHA = 0.7   # busy-term concavity, fitted on data/calib solo gap cells only

def solve(names, freqs, gaps, ks, I, iters=200):
    """Returns busy fractions d, slowdowns S, periods (ms). Damped fixed point."""
    n = len(names); d = [1.0] * n; S = [1.0] * n; per = [0.0] * n
    for _ in range(iters):
        for i in range(n):
            p = sum(d[j] * I.pressure(names[j], freqs[j]) for j in range(n) if j != i)
            S[i] = max(I.slowdown(names[i], freqs[i], p), 0.05)
            t = ks[names[i]].t(freqs[i]) * S[i]
            per[i] = t + gaps[i]
            d[i] = 0.5 * d[i] + 0.5 * t / per[i]
    return d, S, per

def simulate3(names, freqs, gaps, hw, ks, I, independent=False):
    """rates (it/s), budgeted power (W, package minus CPU cores), host W, busy fractions, slowdowns."""
    d, S, per = solve(names, freqs, gaps, ks, I)
    xing = hw.xing if independent else 0.0
    eta = hw.vr_eff if independent else 1.0
    lost = 1.0 - (hw.retune_loss if independent else 0.0)
    rate, bw, dyn, idle, host = [], 0.0, 0.0, 1.0, 0.0
    for i, nm in enumerate(names):
        k = ks[nm]; f = freqs[i]
        t0 = k.a / f + k.b * (1 + xing)
        p = t0 * S[i] + gaps[i]
        r = lost / p
        rate.append(1000 * r); bw += r * k.mb
        dd = t0 * S[i] / p
        dyn += lost * dd * k.c * hw.vf.phi(f) / S[i]
        idle *= 1 - dd; host += dd * k.host_w
    u = 1 - idle
    if independent and hw.f_split:
        shared = hw.f_w * sum(ks[nm].cu / hw.total_cu * hw.vf.phi(f) for nm, f in zip(names, freqs)) * u ** ALPHA
    else:
        shared = hw.f_w * u ** ALPHA * hw.vf.phi(max(freqs))
    power = hw.a0 + u ** ALPHA * hw.h0 + (dyn + shared) / eta + hw.u_w_per_gbs * bw
    return rate, power, host, d, S
