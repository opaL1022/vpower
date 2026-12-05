"""bwa_ctrl14.py -- M: the minimal controller (coordinator 12-05: X2 -> X5b kept adding rules; user principle "simple functions,
few rules"). No probes, no counterfactual model.

At the committed point, from the requests finished there since it last changed (hook: pop_any_rung, POP restarted on a change of
(i, resets)): a = TTFT-only misses, b = TPOT-only misses, c = both.
- toward yield (Y, +1)            if a - (b + c) > k sqrt(a + b + c)   (TTFT misses are the majority and TPOT has margin)
- toward limit-prefill (-1)       if b - (a + c) > k sqrt(a + b + c)
- otherwise (no misses, or both)  stay.
The test is a sign test at the controller's own k (2.0, X1's confidence); no new constant.
Kept from X2 / X1 unchanged: the stability guard (starved side's queue rising -> step back, direction blocked until it falls), the
load-detector reset -> origin, and the dwell after a move (mean TTFT of the evidence in windows + the guard's smallest test,
2 x 8 windows), during which no decision is taken.
0-SU replay (src/pd/m_replay.py, results/g3/m_replay.txt): from the fixed-arm miss types M rests at Y1 in (a) r11-r15 and between
Y1 and Y2 at r16; in (c) it stays at the origin at r3.5-r5 (no significant majority) and moves toward Y only at r3.
"""
import math

from bwa_ctrl8 import X2


class M(X2):
    pop_any_rung = True

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.dlog = []; self.hold = 0; self.decisions = 0

    def _dwell(self, pop):
        w = sum(t for t, _ in pop) / len(pop) / self.win_ms if pop else 0.0
        return math.ceil(w) + 16

    def _move(self, d, why, pop, a=0, b=0, c=0):
        self.i += d; self.moves += 1; self.accepts += 1
        self.hold = self._dwell(pop); self.sig = {"p": [], "d": []}; self.ref = []
        self.dlog.append(dict(r="accept", why=why, d=d, i=self.i - d, n=len(pop), npop=len(pop), a=a, b=b, c=c))

    def observe(self, tv, tl, pop, Sv, Sl, rho=None, head=None, gap=None):
        if rho is not None:
            self.rho.append(rho); self.rho = self.rho[-self.pop_cap:]
        i0 = self.i
        if self.guard(head, gap):
            self.hold = self._dwell(pop); self.dlog.append(dict(r="guard", why="guard", d=self.i - i0, i=i0, npop=len(pop)))
            self.cur = self.i; return
        r0 = self.resets
        if tv is not None and tl is not None:
            self._loadcheck(tv, tl)
        if self.resets != r0:
            self.blk = {-1: False, +1: False}; self.sig = {"p": [], "d": []}; self.hold = 0
            self.cur = self.i; return
        if self.hold > 0:
            self.hold -= 1; self.cur = self.i; return
        a = b = c = 0
        for t, v in pop[-self.pop_cap:]:
            ft, fv = t > Sl, v > Sv
            if ft and fv: c += 1
            elif ft: a += 1
            elif fv: b += 1
        n = a + b + c
        if n:
            thr = self.k * math.sqrt(n)
            if a - (b + c) > thr and self.i + 1 < self.n and not self.blk[+1]:
                self._move(+1, "ttft", pop, a, b, c)
            elif b - (a + c) > thr and self.i - 1 >= 0 and not self.blk[-1]:
                self._move(-1, "tpot", pop, a, b, c)
        self.cur = self.i
