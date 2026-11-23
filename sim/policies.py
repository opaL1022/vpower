#!/usr/bin/env python3
"""Control policies: each searches its own knobs for the best outcome under a power budget (an upper bound on what
a real controller could reach). Score = geometric mean of throughput normalised to the same mix with no budget."""
import itertools, math
from dataclasses import dataclass
from model import Tenant, simulate, FMAX

FREQS = (600, 800, 1000, 1200, 1400, 1600, 1800, 2000, 2300, 2600, 2900)
DUTIES = tuple(i / 20 for i in range(1, 21))

@dataclass
class Choice:
    knobs: tuple
    result: object
    norm: list
    score: float

def reference(ks, hw):
    """No budget, shared clock at max: same reference for every policy."""
    return simulate([Tenant(k) for k in ks], hw)

def geomean(xs):
    return math.exp(sum(math.log(max(x, 1e-12)) for x in xs) / len(xs))

def _search(ks, hw, budget, grid, indep, accept=None):
    ref = reference(ks, hw); best = None
    for knobs in grid:
        ts = [Tenant(k, f, d) for k, (f, d) in zip(ks, knobs)]
        r = simulate(ts, hw, independent=indep)
        if r.power > budget: continue
        n = [a / b for a, b in zip(r.rate, ref.rate)]
        if accept and not accept(n): continue
        sc = geomean(n)
        if best is None or sc > best.score: best = Choice(knobs, r, n, sc)
    return best or Choice(None, None, [0.0] * len(ks), 0.0)

def _levels(n):
    """Search grid. Four tenants use a coarser grid to stay exhaustive; all policies share the same levels."""
    if n <= 2: return FREQS, DUTIES
    return (600, 1000, 1400, 2000, 2900), (0.25, 0.5, 0.75, 1.0)

def best_idle(ks, hw, budget, accept=None):
    """Clock stays at maximum; each tenant gets its own idle duty. The existing actuator."""
    _, ds = _levels(len(ks))
    return _search(ks, hw, budget, (tuple((FMAX, d) for d in c) for c in itertools.product(ds, repeat=len(ks))), False, accept)

def best_shared_dvfs(ks, hw, budget, accept=None):
    """One clock for everyone, plus idle duty per tenant. What a real GPU could do with hypervisor access."""
    fs, ds = _levels(len(ks))
    return _search(ks, hw, budget, (tuple((f, d) for d in c) for f in fs for c in itertools.product(ds, repeat=len(ks))), False, accept)

def best_independent(ks, hw, budget, accept=None):
    """Hypothetical: each partition has its own clock and voltage, and may still idle (DVFS cannot cut memory power)."""
    fs, ds = _levels(len(ks))
    per = list(itertools.product(fs, ds))
    return _search(ks, hw, budget, itertools.product(per, repeat=len(ks)), True, accept)

POLICIES = {"idle": best_idle, "shared": best_shared_dvfs, "independent": best_independent}

def protect(ks, hw, budget, policy, floor=0.95):
    """Latency protection: tenant 0 must keep >=floor of its unbudgeted throughput; maximise the rest."""
    return POLICIES[policy](ks, hw, budget, accept=lambda n: n[0] >= floor)
