#!/usr/bin/env python3
"""Physics sanity tests that do not need any measured data. Run: python3 -m unittest test_sim"""
import unittest
from model import VF, Kernel, Hardware, Tenant, simulate, solve_stretch, FMAX
from policies import best_idle, best_shared_dvfs, best_independent, protect

HW = Hardware(vf=VF(0.6, 1000), cap_gbs=200, u_w_per_gbs=0.2, a0=4, h0=6, f_w=10)
CORE = Kernel("core", 20, a=900, b=0.0, mb=1, c=60, host_w=6)        # purely clock-bound
MEM = Kernel("mem", 20, a=0, b=2.0, mb=400, c=10, host_w=6)          # purely memory-bound, 200 GB/s

class Physics(unittest.TestCase):
    def test_core_time_scales_with_f_mem_does_not(self):
        fast, slow = simulate([Tenant(CORE, 2900)], HW), simulate([Tenant(CORE, 1450)], HW)
        self.assertAlmostEqual(fast.rate[0] / slow.rate[0], 2.0)
        self.assertAlmostEqual(simulate([Tenant(MEM, 2900)], HW).rate[0], simulate([Tenant(MEM, 1450)], HW).rate[0])
    def test_two_saturating_tenants_halve(self):
        r = simulate([Tenant(MEM), Tenant(MEM)], HW)
        self.assertAlmostEqual(r.s, 2.0, places=5)
        self.assertAlmostEqual(sum(r.bw), 200, places=3)
    def test_core_tenant_does_not_feel_memory_tenant(self):
        self.assertAlmostEqual(simulate([Tenant(CORE), Tenant(MEM)], HW).rate[0], simulate([Tenant(CORE)], HW).rate[0], delta=2)
    def test_idle_scales_rate_linearly(self):
        self.assertAlmostEqual(simulate([Tenant(CORE, d=0.5)], HW).rate[0], simulate([Tenant(CORE)], HW).rate[0] / 2)
    def test_power_monotonic_in_f(self):
        ps = [simulate([Tenant(CORE, f)], HW).power for f in (600, 1200, 2000, 2900)]
        self.assertEqual(ps, sorted(ps))
    def test_dvfs_saves_more_than_idle_at_same_rate(self):
        idle = simulate([Tenant(CORE, 2900, d=0.5)], HW); dvfs = simulate([Tenant(CORE, 1450)], HW)
        self.assertAlmostEqual(idle.rate[0], dvfs.rate[0])
        self.assertLess(dvfs.power, idle.power)
    def test_flat_voltage_dvfs_saves_only_memory_free_part(self):
        hw = Hardware(vf=VF(1.0, 600), cap_gbs=200, u_w_per_gbs=0.2, a0=4, h0=6, f_w=0)
        # same energy per iteration in the core domain, but DVFS keeps the always-busy h0 on: idle wins without voltage scaling
        self.assertAlmostEqual(simulate([Tenant(CORE, 1450)], hw).power - 0.5 * hw.h0, simulate([Tenant(CORE, 2900, d=0.5)], hw).power)
    def test_costs_only_charge_independent(self):
        hw = Hardware(vf=HW.vf, cap_gbs=200, u_w_per_gbs=0.2, a0=4, h0=6, f_w=10, vr_eff=0.8, xing=0.1, retune_loss=0.05)
        t = [Tenant(MEM), Tenant(CORE)]
        self.assertEqual(simulate(t, hw).power, simulate(t, HW).power)
        self.assertGreater(simulate(t, hw, independent=True).power, simulate(t, HW, independent=True).power)
        self.assertLess(simulate(t, hw, independent=True).rate[0], simulate(t, HW, independent=True).rate[0])

class Policies(unittest.TestCase):
    MIX = [CORE, MEM]
    def test_all_respect_budget(self):
        for pol in (best_idle, best_shared_dvfs, best_independent):
            r = pol(self.MIX, HW, 60)
            self.assertLessEqual(r.result.power, 60 + 1e-6, pol.__name__)
    def test_independent_at_least_shared(self):
        for b in (40, 50, 60, 80):
            self.assertGreaterEqual(best_independent(self.MIX, HW, b).score + 1e-9, best_shared_dvfs(self.MIX, HW, b).score)
    def test_independent_beats_idle_for_core_plus_mem(self):
        self.assertGreater(best_independent(self.MIX, HW, 50).score, best_idle(self.MIX, HW, 50).score)
    def test_huge_budget_changes_nothing(self):
        for pol in (best_idle, best_shared_dvfs, best_independent):
            self.assertAlmostEqual(pol(self.MIX, HW, 1000).score, 1.0, places=6)
    def test_protect_keeps_victim(self):
        r = protect(self.MIX, HW, 85, "independent")
        self.assertGreaterEqual(r.norm[0], 0.95)

if __name__ == "__main__":
    unittest.main()
