"""bwa_ctrl8.py -- X2: X1 (bwa_ctrl7, not modified) made queue-aware + a stability guard (12-05, coordinator items 1-2).

Ladder: index 0 = smallest prefill share ... origin o = pd_prio_go ... n-1 = largest prefill share (decode yields every step).

1. Queue-aware counterfactual (option (i), chosen over (ii) "measure attainment directly" -- see MEASURE "G3 X2"):
   a request's TTFT = solo service s (= TTFT SLO / k_v1) + wait w. Work-conserving prefill: busy share rho = lambda * work / T_l,
   so at a rung with T_l' the busy share is rho' = rho * T_l / T_l' (rho measured at the committed rung only -- never at the
   candidate, whose rho is a symptom of the backlog left by the previous rung), and the M/M/1 wait scales by
   f(rho') / f(rho), f(r) = r / (1 - r). TTFT' = s * T_l / T_l' + w * f(rho') / f(rho); rho' >= 1 -> TTFT' = inf.
   TPOT' = TPOT * T_v / T_v' (decode is batch-service bound; its yield gaps are already in T_v).
   No new constant: rho is the hook's bp / dt, k_v1 = 7.5 is the scoring definition.
2. Stability guard (the direct lower-bound guarantee; replaces ES8's budget B): on the committed rung, a one-sided multi-scale
   trend test on each side's queue signal -- prefill: queue-head wait (ms); decode: mean decode gap -- with the threshold
   z(eps) of X1's load detector (noise-derived: SE from the windows themselves). If the side that the current x starves has a
   rising queue (prefill when x < o, decode when x > o): step one rung back toward the origin and block moves away from it until
   that signal shows a significant fall (or a load change resets). A rising queue on the side x already favours is not acted on.
   Also: when rho >= 1 at the committed rung (backlog), the wait model is undefined -> no probe that lowers T_l is accepted.
3. Dwell after an accepted move >= mean TTFT of the population (queue turnover, Little) + the guard's smallest test (16 windows).
4. Population (the hook): requests finished while at the origin only, frozen elsewhere ((A) principle: the controller's own moves
   must not move its objective; 972415 (c): w_l collapsed at pm40). X2 has no weights at all -- the population IS the objective.
Everything else (paired probes, corner test with Student-t k, waits, load detector) is X1's.
"""
import math
from statistics import NormalDist

from bwa_ctrl7 import X1, flip_dT


def dpass_q(pop, Sv, Sl, s_l, Tv, Tl, rho, dv, dl):
    """change in #requests meeting both SLOs if T moved by (dv, dl), with the queue-aware TTFT model."""
    if Tv + dv <= 0 or Tl + dl <= 0:
        return -len(pop)
    rv = Tv / (Tv + dv); rl = Tl / (Tl + dl)
    r2 = rho * rl
    if r2 >= 1:
        qf = math.inf
    else:
        qf = (r2 / (1 - r2)) / (rho / (1 - rho)) if rho > 0 else 1.0
    n = 0
    for t, v in pop:
        w = max(0.0, t - s_l)
        t2 = s_l * rl + (w * qf if w > 0 else 0.0)
        n += (t2 <= Sl and v * rv <= Sv) - (t <= Sl and v <= Sv)
    return n


class X2(X1):
    K_V1 = 7.5   # SCOREBOARD v1 SLO = 7.5 x solo (scoring definition, not a tuning constant)

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.zg = NormalDist().inv_cdf(1 - self.eps)   # one-sided guard threshold from eps (same budget as the detector)
        self.sig = {"p": [], "d": []}; self.blk = {-1: False, +1: False}
        self.rho = []; self.guards = 0; self._pop_last = None; self.win_ms = 50.0

    def _trend(self, xs):
        """+1 significant rise, -1 significant fall, 0 none: last m vs previous m at the scales m = 8, 16, ... dividing len."""
        n = len(xs); m = 8
        while 2 * m <= n:
            if n % m == 0:
                a = xs[n - 2 * m:n - m]; b = xs[n - m:]
                ma, mb = sum(a) / m, sum(b) / m
                va = sum((x - ma) ** 2 for x in a) / (m - 1); vb = sum((x - mb) ** 2 for x in b) / (m - 1)
                se = math.sqrt((va + vb) / m)
                if se > 0 and abs(mb - ma) > self.zg * se:
                    return 1 if mb > ma else -1
            m *= 2
        return 0

    def guard(self, head, gap):
        """called on non-probe windows at the committed rung."""
        for key, x, starve_side, back in (("p", head, -1, +1), ("d", gap, +1, -1)):
            if x is None:
                continue
            xs = self.sig[key]; xs.append(x)
            if len(xs) > self.pop_cap:
                del xs[:len(xs) - self.pop_cap // 2]
            tr = self._trend(xs)
            if tr > 0 and (self.i - self.o) * starve_side > 0:   # the side x starves is queueing up
                self.i += back; self.blk[starve_side] = True; self.guards += 1
                self.sig = {"p": [], "d": []}; self.ref = []
                return True
            if tr > 0 and self.i == self.o:
                self.blk[starve_side] = True
            if tr < 0:
                self.blk[starve_side] = False
        return False

    def observe(self, tv, tl, pop, Sv, Sl, rho=None, head=None, gap=None):
        if self.probe is None:
            if rho is not None:
                self.rho.append(rho); self.rho = self.rho[-self.pop_cap:]
            if self.guard(head, gap):
                self.cur = self._rung(); return
            r0 = self.resets
            if tv is not None and tl is not None:
                self._loadcheck(tv, tl)
            if self.resets != r0:
                self.blk = {-1: False, +1: False}; self.sig = {"p": [], "d": []}
            for d in (-1, +1):
                self.wait[d] = max(0, self.wait[d] - 1)
            d = self.nextd
            if not (0 <= self.i + d < self.n) or self.blk[d]:
                d = -d
            if 0 <= self.i + d < self.n and not self.blk[d] and self.wait[d] == 0 and tv is not None and tl is not None:
                self.probe = dict(d=d, pairs=[], pos=0, a=None); self.probes += 1; self.nextd = -d
            self.cur = self._rung(); return
        super().observe(tv, tl, pop, Sv, Sl)

    def _end(self, r):
        """after an accepted move: dwell >= the time the queueing effect needs to show (coordinator item 2) -- the mean TTFT of
        the population (Little: queue turnover) in windows, plus the guard's smallest test (2 x 8 windows); no probe meanwhile,
        the guard watches the new rung."""
        acc = r == "accept"
        super()._end(r)
        if acc and self._pop_last:
            w = math.ceil(sum(t for t, _ in self._pop_last) / len(self._pop_last) / (self.win_ms)) + 16
            self.wait = {-1: max(self.wait[-1], w), +1: max(self.wait[+1], w)}
            self.sig = {"p": [], "d": []}

    def _decide(self, pop, Sv, Sl):
        p = self.probe; pr = p["pairs"]; n = len(pr)
        if n < 2:
            return None
        Tv = sum(a for a, _, _, _ in pr) / n; Tl = sum(b for _, b, _, _ in pr) / n
        dvs = [c - a for a, _, c, _ in pr]; dls = [d - b for _, b, _, d in pr]
        dv = sum(dvs) / n; dl = sum(dls) / n
        sv = math.sqrt(sum((x - dv) ** 2 for x in dvs) / (n - 1) / n); sl = math.sqrt(sum((x - dl) ** 2 for x in dls) / (n - 1) / n)
        P = pop[-self.pop_cap:]; self._pop_last = P
        if not P:
            return "reject"
        rho = sum(self.rho) / len(self.rho) if self.rho else 0.0
        k = self._tq(n - 1)
        if rho >= 1:   # backlog: wait model undefined; never accept lowering T_l
            if dl - k * sl < 0:
                return "reject" if (dl + k * sl) <= 0 or n * 2 * self.block >= self.pmax_tech else None
            return "accept"
        s_l = Sl / self.K_V1
        lcb = dpass_q(P, Sv, Sl, s_l, Tv, Tl, rho, dv - k * sv, dl - k * sl)
        ucb = dpass_q(P, Sv, Sl, s_l, Tv, Tl, rho, dv + k * sv, dl + k * sl)
        self.last = dict(Tv=Tv, Tl=Tl, rho=rho, k=k, n=n, dv=dv, dl=dl, sv=sv, sl=sl, lcb=lcb, ucb=ucb, npop=len(P))
        if lcb > 0:
            return "accept"
        if ucb <= 0:
            return "reject"
        fv, fl = flip_dT(P, Sv, Sl, Tv, Tl)
        if (k * sv < fv and k * sl < fl) or n * 2 * self.block >= self.pmax_tech:
            return "reject"
        return None
