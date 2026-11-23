#!/usr/bin/env python3
"""Interference v2 (PREREG2): T_a = T_a,solo(f) * S_a,f(d_b * P_b,f). Works for shared clock and, by extrapolation,
different clocks: S is read at the victim's clock and P at the neighbour's clock."""
import json
from dataclasses import dataclass
from fit import hardware, kernels
from fit2 import interp
from model import Kernel, Tenant
F0, F1 = 1200, 2900
def _w(f):
    """weight of F1 when interpolating on 1/f; clamped to the calibrated range (no extrapolation in clock)"""
    return min(1.0, max(0.0, (1 / F0 - 1 / f) / (1 / F0 - 1 / F1)))
class Interference:
    def __init__(self, cal2): self.c = cal2
    def pressure(self, k, f):
        w = _w(f); return (1 - w) * self.c["P"][f"{k}_{F0}"] + w * self.c["P"][f"{k}_{F1}"]
    def slowdown(self, k, f, p):
        w = _w(f); return (1 - w) * interp(self.c["S"][f"{k}_{F0}"], p) + w * interp(self.c["S"][f"{k}_{F1}"], p)
def load():
    cal = json.load(open("calib.json")); cal2 = json.load(open("calib2.json"))
    ks = {n: kernels(cal)[f"{n}_20"] for n in ("ffma", "triad", "gemm")}
    g = cal2["g2k"]; ks["g2k"] = Kernel("g2k", 20, g["a"], g["b"], g["mb"], g["c"], g["host_w"])
    return hardware(cal), ks, Interference(cal2)
def simulate2(names, freqs, duties, hw, ks, I):
    """Two tenants. Returns rates (it/s), budgeted power (W, package minus CPU cores), host W."""
    rate, dyn, bw, idle, host = [], 0.0, 0.0, 1.0, 0.0
    for i in range(2):
        j = 1 - i; k = ks[names[i]]
        s = I.slowdown(names[i], freqs[i], duties[j] * I.pressure(names[j], freqs[j]))
        s = max(s, 0.0)
        t0 = k.t(freqs[i]); t = t0 * s
        r = duties[i] / t
        rate.append(1000 * r); bw += r * k.mb
        dyn += duties[i] * k.c * hw.vf.phi(freqs[i]) * min(1.0, t0 / t)
        idle *= 1 - duties[i]; host += duties[i] * k.host_w
    u = 1 - idle
    power = hw.a0 + u * (hw.h0 + hw.f_w * hw.vf.phi(max(freqs))) + dyn + hw.u_w_per_gbs * bw
    return rate, power, host
