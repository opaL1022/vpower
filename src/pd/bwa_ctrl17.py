"""bwa_ctrl17.py -- M3 (12-05 night): M2b with the block's evidence padded by near-misses (pd/MEASURE.md "G3 M3").

M2b's limit: the evidence is the SLO misses only, ~1% of requests at the @99% target, so a 500-request block often holds fewer than
the floor(k^2)+1 = 5 misses the sign test needs and M2b does not move (slow at (a) r11-r13). M3 keeps M2b's block, test, dwell and
limit-prefill-side guard, and changes only what counts as evidence:
  - a block with no miss meets the target -> no evidence, stay (as M2b);
  - a block with >= 5 misses -> M2b's test on the misses (a TTFT-only, b TPOT-only, c both);
  - a block with 1..4 misses -> padded with the nearest near-misses (non-missing requests with the largest
    max(TTFT/SLO_TTFT, TPOT/SLO_TPOT)) up to 5; a near-miss counts on the side whose ratio is larger.
No new constant (5 and N = 500 as in M2b). Symmetric. Replay (results/g3/t3_sim_q0.99.txt, 14 replicas): (a) r12 0.996-0.999 /
r13 0.996-0.999 (M2b 0.984-0.988 / 0.989-0.992), (c) no step into the limit-prefill side.
"""
import math

from bwa_ctrl15 import M2
from bwa_ctrl16 import M2b


class _T3(M2):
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
        nv = math.floor(self.k * self.k) + 1
        ms = [(t, v) for t, v in blk if t > Sl or v > Sv]
        a = b = c = 0
        for t, v in ms:
            ft, fv = t > Sl, v > Sv
            if ft and fv: c += 1
            elif ft: a += 1
            else: b += 1
        pad = 0
        if 0 < len(ms) < nv:
            near = sorted(((t, v) for t, v in blk if t <= Sl and v <= Sv), key=lambda z: max(z[0] / Sl, z[1] / Sv))[-(nv - len(ms)):]
            for t, v in near:
                if t / Sl > v / Sv: a += 1
                else: b += 1
            pad = len(near)
        n = a + b + c; thr = self.k * math.sqrt(n) if n else 0.0
        if n and a - (b + c) > thr and self.i + 1 < self.n and not self.blk[+1]:
            self._move(+1, "ttft", blk, a, b, c)
            self.dlog[-1]["pad"] = pad
        elif n and b - (a + c) > thr and self.i - 1 >= 0 and not self.blk[-1]:
            self._move(-1, "tpot", blk, a, b, c)
            self.dlog[-1]["pad"] = pad
        else:
            self.dlog.append(dict(r="stay", why="stay", d=0, i=self.i, npop=len(blk), a=a, b=b, c=c, pad=pad))
        self.cur = self.i


class M3(M2b, _T3):
    """MRO: M3 -> M2b -> _T3 -> M2 -> M: M2b's dwell / guard-side wrapper calls _T3.observe."""
    pass
