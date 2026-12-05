"""bwa_ctrl6.py -- ES9: copy-free subclass of bwa_ctrl5.ES8 (not modified) for the 12-05 weight fix (pd/MEASURE.md "G3 權重 (A) 修正").
The only change: the controller keeps the measured (T_v, T_l) pairs of the reference windows (acc_cur) and of the probe windows
(acc_c) instead of their J values, and every J comparison (SPRT increment, accept / reject difference, budget) is computed with
ONE weight vector -- the one passed to the current observe() -- applied to both sides. ES8 stored J values computed with the
weights of the window they came from, so a weight change between the reference and the probe windows showed up as a J
difference. With weights that only change in clean contention windows (the caller's job) this is the "J difference at fixed
weights" bookkeeping; it is not a new rule. With constant weights ES9 makes exactly the same decisions as ES8.
dgate=True (for a ladder with rungs on both sides of the origin, e.g. pyhook44's decode-yield rungs Y1/Y2/Y4 at index < o): the
model gate becomes directional -- from the origin, a probe toward the victim-protecting side (index > o) is not started while
w_v*beta < w_l/2, and a probe toward the pressurer-favouring side (index < o) is not started while w_l < w_v*beta/2. dgate=False
is ES8's gate (no probe at all from the origin while w_v*beta < w_l/2).
"""
import statistics as st

from bwa_ctrl5 import ES8


class _Pairs(list):
    """list of (tv, tl); .J(w) gives the per-window J values under w."""
    def J(self, w):
        return [w[0] * a + w[1] * b for a, b in self]


class ES9(ES8):
    def __init__(self, *a, dgate=False, **k):
        super().__init__(*a, **k)
        self.dgate = dgate
        self.acc_cur = _Pairs(); self.acc_c = _Pairs()

    def observe(self, w, mv, ml):
        J = lambda tv, tl: w[0] * tv + w[1] * tl
        meas = J(mv, ml); P, n = self.P, self.n
        mixed = self.lag and self.cur == self.o and self.prev != self.o
        if self.cur == self.o and not mixed:
            self.sv += mv; self.sl += ml; self.ni += 1
            self.wn += 1; dv = mv - self.wmv; self.wmv += dv / self.wn; self.wsv += dv * (mv - self.wmv)
            dl = ml - self.wml; self.wml += dl / self.wn; self.wsl += dl * (ml - self.wml)
        if self.eps is not None and self.ni >= self.NI0:
            jinf = J(self.sv / self.ni, self.sl / self.ni)
            if self.bmode == "capped" and self.cur == self.o and not mixed: self.B += self.eps * jinf
            else: self.B += meas - jinf + self.eps * jinf
            if self.cand is not None: self.wl = max(self.wl, jinf - meas)
        self.prev = self.cur
        self.t += 1
        if self.cand is None:
            self.acc_cur.append((mv, ml))
            if self.eps is not None and self.i != self.o and self.ni >= self.NI0 and self.B < 0:
                self.i = self.o; self.acc_cur = _Pairs(); self.step = 1; self.dirn = -1; self.wait = self.backoff
                self.backoff = min(2 * self.backoff, self.bmax); self.resets += 1; return
            if len(self.acc_cur) >= P:
                self.acc_cur = _Pairs(self.acc_cur[-P:])
                if self.wait > 0 and self.use_backoff: self.wait -= 1; return
                if self.gate and not self.dgate and self.i == self.o and w[0] * self.beta_d < w[1] / 2: return
                if self.eps is not None and (self.ni < self.NI0 or self.B < 0): return
                jmp = (self.jnext or self.jlo) and self.i == self.o
                if jmp: nxt = n - 1 if self.jnext else 0
                else:
                    nxt = max(0, min(n - 1, self.i + self.dirn * self.step))
                    if nxt == self.i: self.dirn = -self.dirn; self.step = 1; nxt = max(0, min(n - 1, self.i + self.dirn))
                if nxt == self.i: return
                if self.gate and self.dgate and self.i == self.o:
                    if nxt > self.o and w[0] * self.beta_d < w[1] / 2:
                        if self.o > 0 and not (w[1] < w[0] * self.beta_d / 2): self.dirn = -1   # try the other side next time
                        return
                    if nxt < self.o and w[1] < w[0] * self.beta_d / 2:
                        if self.o < n - 1: self.dirn = +1
                        return
                if self.lossmem and self.B < self.lm.get(nxt, 0.0): return
                if jmp: self.jnext = False; self.jlo = False
                self.cand = nxt; self.acc_c = _Pairs(); self.probes += 1; self.wl = 0.0; self.S = 0.0
        else:
            self.acc_c.append((mv, ml))
            m = self.m; hJ = self.hk * self.m * (P ** 0.5) / 3; h = hJ
            abort = False if (self.eps is None or self.abort_mode == "sprt") else (self.B < -hJ if self.abort_mode == "Bh" else self.B < 0)
            ref = st.mean(self.acc_cur.J(w)) if self.acc_cur else meas
            if self.seq:
                # S re-summed at the current weights (weights are frozen during a probe, so this equals the running sum)
                self.S = sum(x - ref for x in self.acc_c.J(w))
                done = abort or self.S > h or self.S < -h or len(self.acc_c) >= self.pmax
            else:
                done = abort or len(self.acc_c) >= P
            if done:
                d = st.mean(self.acc_c.J(w)) - ref if self.acc_cur else -1
                self.hist[self.cand] = st.mean(self.acc_c.J(w))
                if self.acc_cur: self.hist[self.i] = ref
                if self.seq: d = (2 * m if self.S > h else (-2 * m if self.S < -h else 0.0))
                if abort: self.aborts += 1; d = -9
                self.decide_w.append(len(self.acc_c))
                if d > m:
                    self.dirn = 1 if self.cand > self.i else -1; self.i = self.cand; self.acc_cur = _Pairs(self.acc_c)
                    self.fails = 0; self.backoff = 1
                elif d >= -m and abs(self.cand - self.i) < n - 1 and 0 < self.cand < n - 1 and self.cand != self.o:
                    self.step = 2 * abs(self.cand - self.i)
                else:
                    if self.lossmem: self.lm[self.cand] = max(self.lm.get(self.cand, 0.0), self.wl)
                    self.dirn = -1 if self.cand > self.i else 1; self.step = 1; self.fails += 1
                    if self.fails >= 2 or self.i == self.o or self.i == 0 or self.i == n - 1:
                        self.wait = self.backoff; self.backoff = min(2 * self.backoff, self.bmax); self.fails = 0
                self.cand = None
