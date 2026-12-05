"""bwa_ctrl12.py -- X5: X3 (+ X3L's decision records; bwa_ctrl9/10 not modified) with local counterfactual evidence.

Coordinator 12-05 (after X4 973423): the population is collected at whatever rung is committed, not only at the origin. (A) was
about weights feeding back on themselves; X3 has no weights, and the counterfactual asks "evaluate the neighbour from the current
point", for which the current rung's requests are the local evidence. Kept: both-directions flip count 0 when everything misses
(stays), the stability guard (starved side's queue rising -> step back), load-detector reset -> origin.
Two parts, both needed per the 0-SU evidence (results/g3/x3l_973185/swap_replay_*.txt, results/g3/x4_973423/popsize_replay.txt):
1. Population = requests finished at the committed rung while not probing, since the committed point last changed (accept or
   load-detector reset) -- the hook restarts its POP on a change of (i, resets). Without the restart the population after a move
   is the old rung's, and at r11-r13 it is r1-r8 requests (stale: LCB 0 -> pmax reject; with this rate's requests LCB 4-5).
2. Missing evidence is "undecided", not "reject": a probe whose UCB <= 0 comes from a population with no SLO miss at all and too
   few requests to rule out a 1% miss rate (the v1 @99% attainment target) at the test's own confidence -- N < ln(1/alpha) / 0.01,
   alpha = 1 - Phi(k) (rule of three generalised; k = 2 -> N < 378) -- keeps measuring until the existing probe-length cap.
   An empty population likewise. (X4 973423: short probes with 1-12 requests were rejected and the waits doubled.)
"""
import math
from statistics import NormalDist

from bwa_ctrl10 import X3L


class X5(X3L):
    pop_any_rung = True
    TARGET = 0.99   # v1 @99% attainment (scoring definition, not a tuning constant)

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        alpha = 1 - NormalDist().cdf(self.k)
        self.nmin = math.log(1 / alpha) / (1 - self.TARGET)
        self.undecided = 0

    def _decide(self, pop, Sv, Sl):
        n = len(self.probe["pairs"])
        capped = n * 2 * self.block >= self.pmax_tech
        P = pop[-self.pop_cap:]
        if not P:
            return "reject" if capped else None
        nd = len(self.dlog)
        r = super()._decide(pop, Sv, Sl)
        if r == "reject" and not capped and self.last is not None and self.last.get("ucb", 1) <= 0:
            miss = sum(1 for t, v in P if not (t <= Sl and v <= Sv))
            if miss == 0 and len(P) < self.nmin:
                del self.dlog[nd:]; self.undecided += 1
                return None
        return r
