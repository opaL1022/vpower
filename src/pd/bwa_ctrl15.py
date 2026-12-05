"""bwa_ctrl15.py -- M' (M2): M (bwa_ctrl14) without the load detector and its reset -> origin (coordinator 12-05, after X5b 973658
was pulled back to the origin at r15 / r16 by resets at a constant load). One rule fewer.

Evidence = blocks of N requests finished at the committed point after the dwell; one sign test per full block, then a fresh
block (one look per N requests -- testing after every request inflates the false-move rate: in the 0-SU timeline replay the
per-request version stepped into the limit-prefill side at (c) r3.5-r4 in 4 of 4 replicates, the block version in 0 of 4;
results/g3/m2_sim.txt vs m2_sim_full.txt). A move clears the block.
N = (floor(k^2) + 1) / (1 - 0.99) = 500 at k = 2: the sign test's smallest decisive count (all misses of one type:
n > k sqrt(n) -> n >= 5) at the v1 @99% miss rate (scoring definition) -- not hand-picked.
A load change shows up in the next block's miss types and M' walks back by itself. The stability guard is kept.
"""
import math

from bwa_ctrl14 import M


class M2(M):
    pop_in_probe = True   # hook: keeps pop_total (cumulative count of the population feed); M never probes

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.N = round((math.floor(self.k * self.k) + 1) / (1 - 0.99))
        self.pop_total = 0; self.mark = 0

    def observe(self, tv, tl, pop, Sv, Sl, rho=None, head=None, gap=None):
        if rho is not None:
            self.rho.append(rho); self.rho = self.rho[-self.pop_cap:]
        i0 = self.i
        if self.guard(head, gap):
            self.hold = self._dwell(pop); self.mark = self.pop_total
            self.dlog.append(dict(r="guard", why="guard", d=self.i - i0, i=i0, npop=len(pop)))
            self.cur = self.i; return
        if self.hold > 0:
            self.hold -= 1; self.mark = self.pop_total; self.cur = self.i; return
        m = self.pop_total - self.mark
        if m < self.N or len(pop) < self.N:
            self.cur = self.i; return
        blk = pop[-self.N:]; self.mark = self.pop_total
        a = b = c = 0
        for t, v in blk:
            ft, fv = t > Sl, v > Sv
            if ft and fv: c += 1
            elif ft: a += 1
            elif fv: b += 1
        n = a + b + c; thr = self.k * math.sqrt(n) if n else 0.0
        if n and a - (b + c) > thr and self.i + 1 < self.n and not self.blk[+1]:
            self._move(+1, "ttft", blk, a, b, c)
        elif n and b - (a + c) > thr and self.i - 1 >= 0 and not self.blk[-1]:
            self._move(-1, "tpot", blk, a, b, c)
        else:
            self.dlog.append(dict(r="stay", why="stay", d=0, i=self.i, npop=len(blk), a=a, b=b, c=c))
        self.cur = self.i
