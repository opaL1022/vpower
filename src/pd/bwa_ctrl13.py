"""bwa_ctrl13.py -- X5b: X5 (bwa_ctrl12, not modified) with the two starvation fixes the 973574 GPU test showed are needed.

973574 (2 GPU, X5): population 0 in 25,561 of 25,884 windows, 17 probes in the whole (a) run, probing 92-100% of windows, 3
decisions; (a) v1 @90% 12.75 (< pd_prio_go 12.88-12.98), (c) @99% 2.20. Cause: the hook fed the population only while not
probing, and an "undecided" probe never ended -- the probe-length cap counts complete pairs (windows where both sides were busy),
which accumulate slowly at low load, and an empty population is undecided -> probe forever -> no population.
1. The population is also fed during a probe's committed-rung blocks (hook: pop_in_probe; X4's feed, without X4's cut at the
   probe start: the population is still everything since the committed point last changed).
2. The probe-length cap counts windows of the probe (pos), not complete pairs -- the same cap value (pmax_tech), bounded in time.
3. Probes ended by the cap with no usable population are recorded in the decision log (why = "cap-nopop").
"""
from bwa_ctrl12 import X5


class X5b(X5):
    pop_in_probe = True   # hook: feed during the probe's committed-rung blocks
    # (no pop_total cut: X5 keeps the whole population since the last (i, resets) change)

    def _decide(self, pop, Sv, Sl):
        p = self.probe
        capped = p["pos"] >= self.pmax_tech
        if not pop:
            if capped:
                self.dlog.append(dict(r="reject", why="cap-nopop", d=p["d"], i=self.i, n=len(p["pairs"]), pos=p["pos"], npop=0))
                return "reject"
            return None
        if len(p["pairs"]) < 2:
            if capped:
                self.dlog.append(dict(r="reject", why="cap-nopairs", d=p["d"], i=self.i, n=len(p["pairs"]), pos=p["pos"], npop=len(pop)))
                return "reject"
            return None
        saved = self.pmax_tech
        try:
            # X1/X5 test n * 2 * block >= pmax_tech; make that equivalent to pos >= pmax_tech for this call
            self.pmax_tech = saved if not capped else len(p["pairs"]) * 2 * self.block
            if not capped:
                self.pmax_tech = 10 ** 9
            return super()._decide(pop, Sv, Sl)
        finally:
            self.pmax_tech = saved
