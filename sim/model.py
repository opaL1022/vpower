#!/usr/bin/env python3
"""Partitioned-GPU steady-state simulator. One function does the physics: simulate().

Each tenant owns a partition and runs one kernel in a loop. Per iteration:
    T(f, s) = a/f + b*s          a/f: core time, b: memory time, s: shared-DRAM stretch (>=1)
With duty d (idle insertion) its rate is d/T. Shared DRAM: if bandwidth demand exceeds C, one s
is found so that total bandwidth equals C. Package power without host CPU threads:
    P = a0 + U*(h0 + F*phi) + u*BW_total + sum_i d_i*c_i*phi(f_i)
where phi(f) = (f/2900) * V(f)^2 with phi(2900)=1, U = 1 - prod(1-d_i) is the fraction of time any tenant is busy,
and F is core-domain power that is on whenever anything is busy, however few CUs are in use.
"""
from dataclasses import dataclass, field, replace

FMAX = 2900.0

@dataclass(frozen=True)
class VF:
    """Normalised voltage: Vmin below f_knee, then linear up to 1.0 at FMAX. Inferred, not measured."""
    vmin: float = 1.0
    f_knee: float = 600.0
    def v(self, f):
        if f <= self.f_knee: return self.vmin
        return self.vmin + (1.0 - self.vmin) * (f - self.f_knee) / (FMAX - self.f_knee)
    def phi(self, f):
        return (f / FMAX) * self.v(f) ** 2

@dataclass(frozen=True)
class Kernel:
    name: str
    cu: int
    a: float        # ms*MHz, core work
    b: float        # ms, memory (and other non-core) time
    mb: float       # MB per iteration
    c: float        # W at phi=1 and this CU count while busy
    host_w: float = 0.0   # W of the host CPU thread polling this tenant (coupling, excluded from budget)
    def t(self, f, s=1.0, xing=0.0):
        return self.a / f + self.b * (1.0 + xing) * s

@dataclass(frozen=True)
class Hardware:
    vf: VF = VF()
    cap_gbs: float = 200.0    # shared DRAM capacity
    u_w_per_gbs: float = 0.2  # uncore + DRAM W per GB/s
    a0: float = 4.0           # package W, GPU and CPU idle
    h0: float = 10.0          # W that turn on with any GPU busy (fabric, polling CPU's non-core part)
    f_w: float = 5.0          # shared core-domain W at phi=1 while anything is busy (F)
    total_cu: int = 40
    f_split: bool = False     # independent clocks: False = F follows the highest clock, True = F split by CU
    # Hardware cost of independent domains. Defaults = free; see compare.py for the swept values.
    vr_eff: float = 1.0       # regulator efficiency applied to core-domain power with per-partition rails
    xing: float = 0.0         # fractional stretch of memory time from clock-domain crossings
    retune_loss: float = 0.0  # fraction of time lost to frequency/voltage transitions

@dataclass(frozen=True)
class Tenant:
    k: Kernel
    f: float = FMAX
    d: float = 1.0

@dataclass
class Result:
    rate: list      # iterations per second, per tenant
    bw: list        # GB/s, per tenant
    s: float
    power: float    # W, package minus host threads (the budgeted quantity)
    host: float     # W, host threads
    @property
    def total_w(self): return self.power + self.host

def solve_stretch(tenants, hw, xing):
    """Smallest s>=1 with total bandwidth <= capacity (bandwidth falls monotonically with s)."""
    def bw(s):
        return sum(t.d * t.k.mb / t.k.t(t.f, s, xing) for t in tenants)  # MB/ms = GB/s
    if bw(1.0) <= hw.cap_gbs: return 1.0
    if all(t.k.b <= 0 for t in tenants): return 1.0
    lo, hi = 1.0, 2.0
    while bw(hi) > hw.cap_gbs and hi < 1e6: hi *= 2
    for _ in range(50):
        mid = (lo + hi) / 2
        if bw(mid) > hw.cap_gbs: lo = mid
        else: hi = mid
    return hi

def simulate(tenants, hw, independent=False):
    """Steady state of tenants on one GPU. independent=True charges the independent-domain costs."""
    xing = hw.xing if independent else 0.0
    eta = hw.vr_eff if independent else 1.0
    lost = 1.0 - (hw.retune_loss if independent else 0.0)
    s = solve_stretch(tenants, hw, xing)
    rate, bw, dyn, idle = [], [], 0.0, 1.0
    for t in tenants:
        r = lost * t.d / t.k.t(t.f, s, xing)
        rate.append(r * 1000.0)
        bw.append(r * t.k.mb)
        dyn += lost * t.d * t.k.c * hw.vf.phi(t.f)
        idle *= 1.0 - t.d
    u_busy = 1.0 - idle
    if independent and hw.f_split:
        shared = hw.f_w * sum(t.d * t.k.cu / hw.total_cu * hw.vf.phi(t.f) for t in tenants)
    else:
        shared = hw.f_w * u_busy * hw.vf.phi(max(t.f for t in tenants))
    power = hw.a0 + u_busy * hw.h0 + (dyn + shared) / eta + hw.u_w_per_gbs * sum(bw)
    host = sum(t.d * t.k.host_w for t in tenants)
    return Result(rate, bw, s, power, host)
