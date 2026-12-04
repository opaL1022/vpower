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

v4.2 options (2026-12-05, after G2 970963), all off by default so v4.1 stays reproducible:
  - bmode="capped": B counts [J(meas) - J(T_inf)] only on windows NOT at inf; inf windows add only the allowance eps * J(T_inf).
    (v4.1, bmode="all", also added the inf windows' deviation from the running mean -- a zero-mean random walk that, with slow
    drift, stayed negative for 96 % of the windows on the GPU and locked moe|pmoe out of probing; its positive excursions were
    also spendable as false budget.) The bound only needs the capped windows: sum_capped [J - J_inf] >= -eps * sum_all J_inf.
  - jump=r: on a weight change, if the beta-linear model is strongly asymmetric (w_v beta_d >= r w_l) the first probe from inf
    goes straight to the floor rung (a linear J in the cap has its optimum at an endpoint); if w_l >= r w_v beta_d the setting
    returns to inf at once (inf is the yardstick, no probe needed). Ordinary ES continues from there.
  - cool=True: a rung whose probe failed is not probed again for cd[r] windows (P, doubling per failure of that rung).
  - lag=True: the first window back at inf after a capped window still carries the cap's effect (chunks in flight on the GPU),
    so with bmode="capped" it is charged like a capped window and kept out of the T_inf mean.
  - backoff / gate / bdir (default True = v4.1 behaviour): False drops, respectively, the waiting after failed probes, the model
    gate at inf (no probe while w_v beta_d < w_l / 2) and the beta-model first direction on a weight change (keeps the old one).
  - rprop=True (Rprop-style step, replaces "double the step when inconclusive" and backoff): an accepted probe multiplies the step
    by 1.5 (rounded, >= 1 rung); a rejected or inconclusive one flips the direction and halves it (>= 1).
  - seq=True (sequential test instead of a fixed P-window hold): S = sum over the probe's windows of [J(cand) - mean J(current)];
    S > +h accepts, S < -h rejects, pmax windows without a decision = inconclusive. h = hk x sigma_J.
  - sig_online=True: sigma_J (for the margin 3 sigma_J / sqrt(P) and for h) is estimated by the controller from the spread of the
    T's measured at inf (Welford), sigma_J = sqrt(w_v^2 var(T_v) + w_l^2 var(T_l)); the harness's sig is then unused.
  - lossmem=True ("first-step loss bound" by experience): remember the worst single-window loss [J_inf - J] seen at a rung in a
    failed probe; a new probe of that rung starts only when B covers it, so a repeat probe cannot overdraw the budget.
"""
import math, statistics as st


class ES41:
    def __init__(self, n, P=4, sig=0.02, margin=None, beta_d=1.0, bmax=128, eps=0.001, wtol=0.0, bmode="all", jump=None, cool=False, lag=False, lossmem=False, backoff=True, gate=True, bdir=True, rprop=False, seq=False, sig_online=False, hk=4.0, pmax=8):
        self.n, self.P, self.beta_d, self.bmax, self.eps, self.wtol = n, P, beta_d, bmax, eps, wtol
        self.m = margin if margin is not None else 3 * sig / math.sqrt(P)
        self.i = 0; self.cand = None; self.dirn = -1; self.step = 1; self.acc_cur = []; self.acc_c = []
        self.lastw = None; self.fails = 0; self.backoff = 1; self.wait = 0
        self.sv = self.sl = 0.0; self.ni = 0; self.B = 0.0; self.NI0 = 2 * P
        self.aborts = 0; self.resets = 0; self.probes = 0; self.cur = 0
        self.bmode, self.jump, self.cool = bmode, jump, cool; self.jnext = False; self.t = 0; self.cd = {}; self.cdu = {}
        self.lag, self.lossmem = lag, lossmem; self.use_backoff, self.gate, self.bdir = backoff, gate, bdir; self.rprop, self.seq, self.sigon, self.hk, self.pmax = rprop, seq, sig_online, hk, pmax; self.wn = 0; self.wmv = self.wml = self.wsv = self.wsl = 0.0; self.S = 0.0; self.decide_w = []; self.prev = 0; self.lm = {}; self.wl = 0.0

    def _changed(self, w):
        if self.lastw is None: return True
        if self.wtol <= 0: return w != self.lastw
        return any(abs(a - b) > self.wtol * max(abs(b), 1e-9) for a, b in zip(w, self.lastw))

    def setting(self, w):
        if self._changed(w):
            if self.bdir: self.dirn = +1 if w[0] * self.beta_d > w[1] else -1
            self.acc_cur = []; self.cand = None; self.lastw = w
            self.fails = 0; self.backoff = 1; self.wait = 0; self.step = 1; self.jnext = False; self.cdu = {}; self.cd = {}
            if self.jump is not None:
                if w[0] * self.beta_d >= self.jump * w[1]: self.jnext = True
                elif w[1] >= self.jump * w[0] * self.beta_d and self.i != 0: self.i = 0; self.dirn = -1
        self.cur = self.cand if self.cand is not None else self.i
        return self.cur

    def sigJ(self, w):
        if not self.sigon or self.wn < 2: return None
        return math.sqrt(w[0] ** 2 * self.wsv / (self.wn - 1) + w[1] ** 2 * self.wsl / (self.wn - 1))

    def observe(self, w, mv, ml):
        w = self.lastw if self.wtol > 0 else w                  # with a tolerance, J uses the weights frozen at the last change
        J = lambda tv, tl: w[0] * tv + w[1] * tl
        meas = J(mv, ml); P, n = self.P, self.n
        mixed = self.lag and self.cur == 0 and self.prev != 0
        if self.cur == 0 and not mixed:
            self.sv += mv; self.sl += ml; self.ni += 1
            self.wn += 1; dv = mv - self.wmv; self.wmv += dv / self.wn; self.wsv += dv * (mv - self.wmv)
            dl = ml - self.wml; self.wml += dl / self.wn; self.wsl += dl * (ml - self.wml)
        if self.eps is not None and self.ni >= self.NI0:
            jinf = J(self.sv / self.ni, self.sl / self.ni)
            if self.bmode == "capped" and self.cur == 0 and not mixed: self.B += self.eps * jinf
            else: self.B += meas - jinf + self.eps * jinf
            if self.cand is not None: self.wl = max(self.wl, jinf - meas)
        self.prev = self.cur
        self.t += 1
        if self.cand is None:
            self.acc_cur.append(meas)
            if self.eps is not None and self.i != 0 and self.ni >= self.NI0 and self.B < 0:
                self.i = 0; self.acc_cur = []; self.step = 1; self.dirn = -1; self.wait = self.backoff
                self.backoff = min(2 * self.backoff, self.bmax); self.resets += 1; return
            if len(self.acc_cur) >= P:
                self.acc_cur = self.acc_cur[-P:]
                if self.wait > 0 and self.use_backoff: self.wait -= 1; return
                if self.gate and self.i == 0 and w[0] * self.beta_d < w[1] / 2: return
                if self.eps is not None and (self.ni < self.NI0 or self.B < 0): return
                jmp = self.jnext and self.i == 0
                if jmp: nxt = n - 1
                else:
                    nxt = max(0, min(n - 1, self.i + self.dirn * self.step))
                    if nxt == self.i: self.dirn = -self.dirn; self.step = 1; nxt = max(0, min(n - 1, self.i + self.dirn))
                if nxt == self.i: return
                if self.cool and nxt != 0 and self.cdu.get(nxt, -1) > self.t: return
                if self.lossmem and self.B < self.lm.get(nxt, 0.0): return
                if jmp: self.jnext = False
                self.cand = nxt; self.acc_c = []; self.probes += 1; self.wl = 0.0; self.S = 0.0
        else:
            self.acc_c.append(meas)
            abort = self.eps is not None and self.B < 0
            sj = self.sigJ(w); m = 3 * sj / math.sqrt(P) if sj is not None else self.m
            if self.seq:
                ref = st.mean(self.acc_cur) if self.acc_cur else meas
                self.S += meas - ref; h = self.hk * (sj if sj is not None else self.m * math.sqrt(P) / 3)
                done = abort or self.S > h or self.S < -h or len(self.acc_c) >= self.pmax
            else:
                done = abort or len(self.acc_c) >= P
            if done:
                d = st.mean(self.acc_c) - st.mean(self.acc_cur) if self.acc_cur else -1
                if self.seq: d = (2 * m if self.S > h else (-2 * m if self.S < -h else 0.0))
                if abort: self.aborts += 1; d = -9
                self.decide_w.append(len(self.acc_c))
                if self.rprop:
                    if d > m:
                        self.dirn = 1 if self.cand > self.i else -1; self.i = self.cand; self.acc_cur = self.acc_c[:]
                        self.step = max(1, round(abs(self.step) * 1.5))
                    else:
                        if self.lossmem and d < -m: self.lm[self.cand] = max(self.lm.get(self.cand, 0.0), self.wl)
                        self.dirn = -1 if self.cand > self.i else 1; self.step = max(1, round(self.step * 0.5))
                    self.cand = None; return
                if d > m:
                    self.dirn = 1 if self.cand > self.i else -1; self.i = self.cand; self.acc_cur = self.acc_c[:]
                    self.fails = 0; self.backoff = 1
                elif d >= -m and abs(self.cand - self.i) < n - 1 and 0 < self.cand < n - 1:
                    self.step = 2 * abs(self.cand - self.i)
                else:
                    if self.lossmem: self.lm[self.cand] = max(self.lm.get(self.cand, 0.0), self.wl)
                    if self.cool and self.cand != 0:
                        self.cd[self.cand] = 2 * self.cd.get(self.cand, P // 2); self.cdu[self.cand] = self.t + self.cd[self.cand]
                    self.dirn = -1 if self.cand > self.i else 1; self.step = 1; self.fails += 1
                    if self.fails >= 2 or self.i == 0 or self.i == n - 1:
                        self.wait = self.backoff; self.backoff = min(2 * self.backoff, self.bmax); self.fails = 0
                self.cand = None


class Beaver:
    """Beaver-type on/off gate (arXiv 2610.02522 as used in G0): cap the pressurer at the lowest rung whenever the victim's
    value is at least the pressurer's (w_v >= w_l), otherwise inf. No measurement feedback."""
    def __init__(self, n): self.n = n
    def setting(self, w): return self.n - 1 if w[0] >= w[1] else 0
    def sigJ(self, w):
        if not self.sigon or self.wn < 2: return None
        return math.sqrt(w[0] ** 2 * self.wsv / (self.wn - 1) + w[1] ** 2 * self.wsl / (self.wn - 1))

    def observe(self, w, mv, ml): pass


# Named versions (kept reproducible). eps is passed separately (v4.1: 0.001; v4.2e and v5: 0.0005).
VERSIONS = {
    "v41":  dict(bmode="all"),
    "v42e": dict(bmode="capped", jump=3.0, cool=True, lag=True, lossmem=True),
    # v5 (2026-12-05 ablation, results/yld/bwa_g0/ablate_v42.txt, ablate_v5.txt): core (J, start at contention, uphill only,
    # step doubling when inconclusive, budget on capped windows) + jump + backoff + model gate + lossmem; cool, lag and the
    # beta first direction were cut (no change in replay retention, lower bound kept).
    "v5":   dict(bmode="capped", jump=3.0, cool=False, lag=False, lossmem=True, backoff=True, gate=True, bdir=False),
    "v5-lossmem": dict(bmode="capped", jump=3.0, cool=False, lag=False, lossmem=False, backoff=True, gate=True, bdir=False),
    "v5+lag": dict(bmode="capped", jump=3.0, cool=False, lag=True, lossmem=True, backoff=True, gate=True, bdir=False),
}
# v5.1 (final, 2026-12-05): G2 ablation 971170 put lag back (v5 without lag missed the -max(nf, eps) bound in 1 cell, v5+lag in 0;
# retention 0.74 vs 0.76) and kept lossmem (v5-lossmem missed it in 3 cells). In 971170 the arm named "v5" is the no-lag version.
VERSIONS["v5.1"] = dict(VERSIONS["v5+lag"])
