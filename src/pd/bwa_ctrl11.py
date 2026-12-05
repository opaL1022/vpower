"""bwa_ctrl11.py -- X4: X3L (bwa_ctrl10 / X3, not modified) with the counterfactual's evidence taken from the probe's own span.

Why (12-05, 973185 X3L decision log, results/g3/x3l_973185/): in (a) every toward-Y probe at r1-r14 was rejected.
- r11 and below: UCB = 0 exactly -- nobody in the population could flip. r12-r14: pmax rejects at n = 100 with LCB 0, UCB 1-4 of
  ~1,000-1,400, although the measured prefill gain was resolved (dl +0.015..0.028, SE 0.005-0.009).
- The population was stale: hook POP (4,000 requests, fed only at origin while not probing) still held mostly r1-r8 requests at
  r11-r13, all far below the SLO; and rho was the mean over the last 4,000 non-probe windows (0.22 at r13 vs 0.47 measured in the
  window). Replay (x3l_swap_replay.py) with the population of the current rate turns one long probe per rate at r12-r14 into an
  accept (LCB 4-5 > 0) and adds no toward-Y accept in (c).
- The load detector's resets are not in the reject path, and an autocorrelation-corrected SE either detected no real rate step
  (VIF from the series since reset includes the step) or changed nothing (VIF from block-demeaned residuals ~1)
  (detector_replay.py) -- so the detector is left as is.
Rule (one, no constant): the counterfactual is evaluated on the same span as the paired T measurements -- the origin requests that
finished during this probe's origin blocks (hook: pop_in_probe), and rho averaged over the probe's windows. With an empty
population the probe continues (no reject on missing evidence) until the existing probe-length cap.
"""
from bwa_ctrl10 import X3L


class X4(X3L):
    pop_in_probe = True

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.pop_total = 0; self._n0 = 0
        self.rho_w = []; self._r0 = 0

    def observe(self, tv, tl, pop, Sv, Sl, rho=None, head=None, gap=None):
        was = self.probe is not None
        if rho is not None:
            self.rho_w.append(rho)
        super().observe(tv, tl, pop, Sv, Sl, rho=rho, head=head, gap=gap)
        if not was and self.probe is not None:   # a probe started in this window
            self._n0 = self.pop_total; self._r0 = len(self.rho_w)
        if self.probe is None and len(self.rho_w) > self.pop_cap:
            self.rho_w = self.rho_w[-self.pop_cap // 2:]; self._r0 = len(self.rho_w)

    def _decide(self, pop, Sv, Sl):
        m = self.pop_total - self._n0
        P = list(pop[-m:]) if m > 0 else []
        if not P:
            n = len(self.probe["pairs"])
            return "reject" if n * 2 * self.block >= self.pmax_tech else None
        keep = self.rho
        span = self.rho_w[self._r0:]
        if span:
            self.rho = span
        try:
            return super()._decide(P, Sv, Sl)
        finally:
            self.rho = keep
