"""bwa_ctrl7.py -- X1: the BWA controller rewritten around one variable (12-05, user principle "兩邊對稱、單一變數 x").

x = the prefill side's share of the GPU, as a position on an ordered ladder (index 0 = smallest prefill share: SM-limited
prefill; ... origin = pd_prio_go; ... last = decode yields every step). Yielding, bandwidth caps and SM limits are only the
means that realise x; the controller never treats one side specially.

Direction = equal marginal value: move x one step in direction d iff the measured move raises the number of requests that
meet BOTH SLOs. The weights are not constants: they are the request population itself (counterfactual counting) --
  for a probe of the neighbour in direction d, with measured busy-time changes dT_v, dT_l against the current rung,
  every recently finished request i (ttft_i, tpot_i) is re-timed as ttft_i * T_l / (T_l + dT_l), tpot_i * T_v / (T_v + dT_v);
  dPass = #pass(re-timed) - #pass(now).  sign(dPass) = sign(w_l s_l - w_v s_v) with w = the request density at each SLO edge
  (no band width, no ln 1.2, no +1-request floor: a side with nobody near its SLO simply contributes 0).

Decision (the only statistical knob is k, the confidence; user-principle class):
  the probe alternates blocks [current, neighbour] of 2 windows each, the first window of a block is discarded (the rung switch
  takes effect within one 50 ms window), so each block pair gives one paired difference (dT_v, dT_l); SE from the pairs.
  LCB = dPass(dT - k SE), UCB = dPass(dT + k SE) (corner test; dPass is monotone in both dT); accept (move) if LCB > 0; reject if
  UCB <= 0; otherwise keep probing until k SE < the T change that flips the nearest request on each side, or the technical cap
  pmax_tech (hand-picked; binding in x1_eval), then reject (stay). k = Student-t quantile at the confidence of k.
Probe cost (the lower bound "不輸 pd_prio_go"): after a rejected probe in direction d the wait before probing d again doubles,
  from one probe length up to the length that makes probing a fraction eps of the time (eps = the user-principle budget);
  an accepted move or a detected load change (multi-scale test of the current rung's T, false-alarm rate eps) resets it; a load
  change also returns x to the origin (the evidence for being off-origin was gathered under the old load) and X1 re-climbs.
Population: the requests finished since the last detected load change (a stationary population), bounded by a memory cap
  (technical, not tuned).
Constants (see MEASURE "G3 X1 改寫" table): k, eps = user principle; block 2 / discard 1 = measured switch lag; probe stop,
  wait, population = derived; memory cap, pmax_tech = technical safety caps only.
"""
import math


def dpass(pop, Sv, Sl, Tv, Tl, dv, dl):
    """change in the number of requests meeting both SLOs if busy-time T moved by (dv, dl)."""
    if Tv + dv <= 0 or Tl + dl <= 0:
        return -len(pop)
    rv, rl = Tv / (Tv + dv), Tl / (Tl + dl)
    return sum((t * rl <= Sl and v * rv <= Sv) - (t <= Sl and v <= Sv) for t, v in pop)


def flip_dT(pop, Sv, Sl, Tv, Tl):
    """smallest |dT| on each side that changes any request's pass/fail on that side (others held) -> the count resolution."""
    bv = bl = float("inf")
    for t, v in pop:
        if t <= Sl and v > 0:   # TPOT edge reachable for requests passing TTFT
            r = Sv / v          # tpot * Tv/(Tv+d) = Sv  ->  d = Tv (v/Sv - 1)
            bv = min(bv, abs(Tv * (1 / r - 1)))
        if v <= Sv and t > 0:
            r = Sl / t
            bl = min(bl, abs(Tl * (1 / r - 1)))
    return bv, bl


_TC = {}


def _tcdf(x, df):
    """Student-t CDF for integer df (closed form, Abramowitz-Stegun 26.7.3/26.7.4); exact, microseconds."""
    df = int(df); th = math.atan(x / math.sqrt(df)); c2 = math.cos(th) ** 2; sn = math.sin(th)
    if df % 2 == 1:
        a = th
        if df > 1:
            term = 1.0; acc = 1.0
            for j in range(1, (df - 3) // 2 + 1):
                term *= (2 * j) / (2 * j + 1) * c2; acc += term
            a += sn * math.cos(th) * acc
        A = 2 * a / math.pi
    else:
        term = 1.0; acc = 1.0
        for j in range(1, (df - 2) // 2 + 1):
            term *= (2 * j - 1) / (2 * j) * c2; acc += term
        A = sn * acc
    return 0.5 + A / 2


class X1:
    def __init__(self, n, origin, k=2.0, eps=0.0005, block=2, pop_cap=4000, pmax_tech=400):
        self.n, self.o, self.k, self.eps, self.block = n, origin, k, eps, block
        self.pop_cap, self.pmax_tech = pop_cap, pmax_tech
        from statistics import NormalDist
        self._tc = _TC   # shared across instances (the t quantiles depend only on k)
        self.zdet = NormalDist().inv_cdf(1 - eps / 2)   # load-change detector threshold (3.48 at eps 0.0005)
        self.i = origin; self.cur = origin
        self.probe = None            # dict(d, pairs, phase, pos, a, b)
        self.wait = {-1: 0, +1: 0}   # windows to wait before probing in that direction
        self.wbase = {-1: None, +1: None}
        self.nextd = +1
        self.ref = []                # (tv, tl) of non-probe windows at the current rung (load-change detection)
        self.moves = self.probes = self.accepts = self.resets = 0
        self.last = None

    # population handling -------------------------------------------------------------------------------------------------
    def _pop(self, pop, Sv, Sl, Tv, Tl, dv, dl):
        """the population = the recent finished requests the caller passes (the hook: those finished since the last detected
        load change), bounded by the memory cap. 12-05 v1 extended back only until k^2 requests were in the counterfactual
        band -> populations of 8-40 requests that could not resolve a 3-4% effect (x1_eval: V1 in (c) never accepted)."""
        return pop[-self.pop_cap:]

    def _tq(self, df, looks=1):
        """t quantile with df degrees of freedom at the one-sided confidence that k has under the normal (k = 2 -> 97.7%),
        the tail split over `looks` tests."""
        if (self.k, df, looks) not in self._tc:
            from statistics import NormalDist
            p = 1 - (1 - NormalDist().cdf(self.k)) / looks; lo, hi = self.k, 1e3
            for _ in range(80):   # bisection on the t CDF (regularised incomplete beta via continued fraction is overkill: numeric)
                mid = (lo + hi) / 2
                if _tcdf(mid, df) < p: lo = mid
                else: hi = mid
            self._tc[(self.k, df, looks)] = hi
        return self._tc[(self.k, df, looks)]

    def _decide(self, pop, Sv, Sl):
        """corner test (frozen 12-05 after x1_eval; the delta-method / per-pair / Bonferroni-look variants were worse there)."""
        p = self.probe; pr = p["pairs"]; n = len(pr)
        if n < 2:
            return None
        Tv = sum(a for a, _, _, _ in pr) / n; Tl = sum(b for _, b, _, _ in pr) / n
        dvs = [c - a for a, _, c, _ in pr]; dls = [d - b for _, b, _, d in pr]
        dv = sum(dvs) / n; dl = sum(dls) / n
        sv = math.sqrt(sum((x - dv) ** 2 for x in dvs) / (n - 1) / n); sl = math.sqrt(sum((x - dl) ** 2 for x in dls) / (n - 1) / n)
        P = self._pop(pop, Sv, Sl, Tv, Tl, dv, dl)
        if not P:
            return "reject"
        k = self._tq(n - 1)   # Student-t quantile at the confidence of k (SE from n pairs; normal k would over-trust n = 2..5)
        lcb = dpass(P, Sv, Sl, Tv, Tl, dv - k * sv, dl - k * sl)
        ucb = dpass(P, Sv, Sl, Tv, Tl, dv + k * sv, dl + k * sl)
        self.last = dict(Tv=Tv, Tl=Tl, k=k, n=n, dv=dv, dl=dl, sv=sv, sl=sl, lcb=lcb, ucb=ucb, npop=len(P))
        if lcb > 0:
            return "accept"
        if ucb <= 0:
            return "reject"
        fv, fl = flip_dT(P, Sv, Sl, Tv, Tl)
        if (k * sv < fv and k * sl < fl) or n * 2 * self.block >= self.pmax_tech:
            return "reject"
        return None

    # main ----------------------------------------------------------------------------------------------------------------
    def observe(self, tv, tl, pop, Sv, Sl):
        """one window: busy-time T of both sides at self.cur (None if a side was idle), the recent finished requests
        [(ttft_ms, tpot_ms)], SLOs in ms. Sets self.cur for the next window."""
        if self.probe is None:
            if tv is not None and tl is not None:
                self._loadcheck(tv, tl)
            for d in (-1, +1):
                self.wait[d] = max(0, self.wait[d] - 1)
            d = self.nextd
            if not (0 <= self.i + d < self.n):
                d = -d
            if 0 <= self.i + d < self.n and self.wait[d] == 0 and tv is not None and tl is not None:
                self.probe = dict(d=d, pairs=[], pos=0, a=None)
                self.probes += 1
                self.nextd = -d
            self.cur = self._rung()
            return
        p = self.probe
        b = self.block; ph = (p["pos"] // b) % 2; first = p["pos"] % b == 0
        if not first and tv is not None and tl is not None:
            if ph == 0:
                p["a"] = (tv, tl)
            elif p["a"] is not None:
                p["pairs"].append((p["a"][0], p["a"][1], tv, tl)); p["a"] = None
        p["pos"] += 1
        if p["pos"] % (2 * b) == 0:
            r = self._decide(pop, Sv, Sl)
            if r is not None:
                self._end(r)
        self.cur = self._rung()

    def _rung(self):
        p = self.probe
        if p is None:
            return self.i
        return self.i + p["d"] if (p["pos"] // self.block) % 2 == 1 else self.i

    def _end(self, r):
        p = self.probe; d = p["d"]; L = max(1, p["pos"])
        if r == "accept":
            self.i += d; self.moves += 1; self.accepts += 1
            self.wait = {-1: 0, +1: 0}; self.wbase = {-1: None, +1: None}; self.ref = []
            self.nextd = d                       # keep going the same way first
        else:
            wb = self.wbase[d] or L
            cap = L * (1 / self.eps - 1)         # waiting this long makes probing an eps fraction of the time
            self.wait[d] = int(min(wb, cap)); self.wbase[d] = min(2 * wb, cap)
        self.probe = None

    def _loadcheck(self, tv, tl):
        """reset the waits on a load change: multi-scale two-sample test of the current rung's T -- whenever the number of
        windows since the last reset is a multiple of m (m = 8, 16, 32, ...), the last m windows vs the m before them.
        Threshold z from eps (per-test false-alarm probability = eps, the same user-principle budget), so a false reset is
        an eps-rare event; amortised O(1) tests per window. m >= 8 only so that the SE estimate exists (technical)."""
        self.ref.append((tv, tl))
        n = len(self.ref); m = 8
        while 2 * m <= n:
            if n % m == 0:
                for j in (0, 1):
                    a = [x[j] for x in self.ref[n - 2 * m:n - m]]; b = [x[j] for x in self.ref[n - m:]]
                    ma, mb = sum(a) / m, sum(b) / m
                    va = sum((x - ma) ** 2 for x in a) / (m - 1); vb = sum((x - mb) ** 2 for x in b) / (m - 1)
                    se = math.sqrt((va + vb) / m)
                    if abs(mb - ma) > self.zdet * se:   # load changed: the evidence for being off-origin is stale -> origin
                        self.wait = {-1: 0, +1: 0}; self.wbase = {-1: None, +1: None}; self.ref = []; self.resets += 1
                        self.i = self.o
                        return
            m *= 2
        if n > self.pop_cap:
            self.ref = self.ref[-(self.pop_cap // 2):]
