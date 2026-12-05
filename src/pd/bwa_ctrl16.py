"""bwa_ctrl16.py -- M2b: M2 (bwa_ctrl15) with the stability guard reduced to its purpose (973863 GPU test).

973863 (2 GPU, M2): (a) v1 @90% 12.92 = pd_prio_go. Every toward-Y move (6) was undone by the guard 0.8-14 s later, and
toward-Y was blocked in 38% of all windows (10,116 / 26,341; r12 82%). Two mechanisms of X2's guard, both by the decode-gap
trend test:
- after a move the guard ran during the dwell and read the step change of the gap that yielding itself causes (the new rung's
  level, not a queue building up) as a rising trend -> step back;
- at the origin, any rising gap trend blocks toward-Y; the gap series is autocorrelated (lag-1 0.5-0.76 at mid load,
  results/g3/ac_973004 analysis), so false trends are frequent -- the same failure as the load detector.
M2b keeps the guard where it protects against what the decision rule cannot catch in time -- the prefill queue running away on
the limit-prefill side (972415 ES9-D: TTFT p50 26.7 s at (c) r4 at pm40) -- and drops the rest:
1. no decode-side guard: the decode side cannot run away (batch bounded; fixed Y1 at (a) r16 misses TPOT but does not collapse),
   and whether TPOT has margin is already the decision rule's condition (misses involving TPOT are a minority);
2. no blocking at the origin (same reason);
3. no guard during the dwell (the derived time the queueing effect needs; its series restart when the dwell ends).
Unit check: an autocorrelated decode gap with a level step per rung no longer undoes the toward-Y moves.
"""
from bwa_ctrl15 import M2


class M2b(M2):
    def observe(self, tv, tl, pop, Sv, Sl, rho=None, head=None, gap=None):
        if self.hold > 0:
            if rho is not None:
                self.rho.append(rho); self.rho = self.rho[-self.pop_cap:]
            self.hold -= 1; self.mark = self.pop_total; self.cur = self.i
            if self.hold == 0:
                self.sig = {"p": [], "d": []}
            return
        if self.i < self.o:   # limit-prefill side: the prefill-queue guard only
            head_ = head
        else:
            self.blk = {-1: False, +1: False}; self.sig = {"p": [], "d": []}; head_ = None
        super().observe(tv, tl, pop, Sv, Sl, rho=rho, head=head_, gap=None)
