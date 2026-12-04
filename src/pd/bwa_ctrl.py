"""bwa_ctrl.py -- BWA v4.1 controller (BWA_PLAN §4), shared by the offline replay (bwa_es_replay.py) and the GPU run (yld_g2.py).

One variable: the pressurer's cap, as an index into a multiplicative ladder (0 = inf = contention, then caps descending).
Per window the caller asks setting(w) for the rung to use, runs the window, and reports the measured progress ratios with
observe(w, T_victim, T_load). J = w_v * T_victim + w_l * T_load with the controller's CURRENT weights.

  - extremum seeking: hold a candidate up to P windows; uphill by > margin (3 sigma / sqrt P) -> move; inconclusive -> double the
    step and probe again the same way (gets across non-unimodal dips, 970823 moe); downhill -> flip, step 1, two failures ->
    wait `backoff` holds (doubling up to bmax);
  - conservative budget (v4.1): B = sum_windows [J(w, T_meas) - J(w, T_inf)] + eps * J(w, T_inf), T_inf = running mean of the T's
    measured at inf (>= 2P windows before any probe). A probe starts only if B >= 0, a running probe is aborted when B < 0, and a
    capped setting falls back to inf when B < 0 -> cumulative J >= (1 - eps) x cumulative contention J, up to one window and the
    T_inf estimation error;
  - a weight change resets step / backoff and takes the first direction from the beta-linear model (probe "cap" first if
    w_v * beta_d > w_l); at inf no probe while w_v * beta_d < w_l / 2.
"""
import math, statistics as st


class ES41:
    def __init__(self, n, P=4, sig=0.02, margin=None, beta_d=1.0, bmax=128, eps=0.001, wtol=0.0):
        self.n, self.P, self.beta_d, self.bmax, self.eps, self.wtol = n, P, beta_d, bmax, eps, wtol
        self.m = margin if margin is not None else 3 * sig / math.sqrt(P)
        self.i = 0; self.cand = None; self.dirn = -1; self.step = 1; self.acc_cur = []; self.acc_c = []
        self.lastw = None; self.fails = 0; self.backoff = 1; self.wait = 0
        self.sv = self.sl = 0.0; self.ni = 0; self.B = 0.0; self.NI0 = 2 * P
        self.aborts = 0; self.resets = 0; self.probes = 0; self.cur = 0

    def _changed(self, w):
        if self.lastw is None: return True
        if self.wtol <= 0: return w != self.lastw
        return any(abs(a - b) > self.wtol * max(abs(b), 1e-9) for a, b in zip(w, self.lastw))

    def setting(self, w):
        if self._changed(w):
            self.dirn = +1 if w[0] * self.beta_d > w[1] else -1; self.acc_cur = []; self.cand = None; self.lastw = w
            self.fails = 0; self.backoff = 1; self.wait = 0; self.step = 1
        self.cur = self.cand if self.cand is not None else self.i
        return self.cur

    def observe(self, w, mv, ml):
        w = self.lastw if self.wtol > 0 else w                  # with a tolerance, J uses the weights frozen at the last change
        J = lambda tv, tl: w[0] * tv + w[1] * tl
        meas = J(mv, ml); P, n = self.P, self.n
        if self.cur == 0: self.sv += mv; self.sl += ml; self.ni += 1
        if self.eps is not None and self.ni >= self.NI0:
            jinf = J(self.sv / self.ni, self.sl / self.ni); self.B += meas - jinf + self.eps * jinf
        if self.cand is None:
            self.acc_cur.append(meas)
            if self.eps is not None and self.i != 0 and self.ni >= self.NI0 and self.B < 0:
                self.i = 0; self.acc_cur = []; self.step = 1; self.dirn = -1; self.wait = self.backoff
                self.backoff = min(2 * self.backoff, self.bmax); self.resets += 1; return
            if len(self.acc_cur) >= P:
                self.acc_cur = self.acc_cur[-P:]
                if self.wait > 0: self.wait -= 1; return
                if self.i == 0 and w[0] * self.beta_d < w[1] / 2: return
                if self.eps is not None and (self.ni < self.NI0 or self.B < 0): return
                nxt = max(0, min(n - 1, self.i + self.dirn * self.step))
                if nxt == self.i: self.dirn = -self.dirn; self.step = 1; nxt = max(0, min(n - 1, self.i + self.dirn))
                if nxt == self.i: return
                self.cand = nxt; self.acc_c = []; self.probes += 1
        else:
            self.acc_c.append(meas)
            abort = self.eps is not None and self.B < 0
            if abort or len(self.acc_c) >= P:
                d = st.mean(self.acc_c) - st.mean(self.acc_cur) if self.acc_cur else -1
                if abort: self.aborts += 1; d = -9
                if d > self.m:
                    self.dirn = 1 if self.cand > self.i else -1; self.i = self.cand; self.acc_cur = self.acc_c[:]
                    self.fails = 0; self.backoff = 1
                elif d >= -self.m and abs(self.cand - self.i) < n - 1 and 0 < self.cand < n - 1:
                    self.step = 2 * abs(self.cand - self.i)
                else:
                    self.dirn = -1 if self.cand > self.i else 1; self.step = 1; self.fails += 1
                    if self.fails >= 2 or self.i == 0 or self.i == n - 1:
                        self.wait = self.backoff; self.backoff = min(2 * self.backoff, self.bmax); self.fails = 0
                self.cand = None


class Beaver:
    """Beaver-type on/off gate (arXiv 2610.02522 as used in G0): cap the pressurer at the lowest rung whenever the victim's
    value is at least the pressurer's (w_v >= w_l), otherwise inf. No measurement feedback."""
    def __init__(self, n): self.n = n
    def setting(self, w): return self.n - 1 if w[0] >= w[1] else 0
    def observe(self, w, mv, ml): pass
