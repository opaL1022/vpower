"""bwa_ctrl3.py -- ES6: copy of bwa_ctrl2.ES5 (bwa_ctrl.py / bwa_ctrl2.py are not modified) with options for the 12-05 replay
"Dhi pmoe weakness" (pd/MEASURE.md "BWA Dhi pmoe 回放"):
  jt="end"   : as ES5 -- the victim-protection jump from contention goes to rung n-1.
  jt="prior" : (1) the jump goes to whichever of the two ladder ends (0, n-1) has the higher J under the current weights, predicted from a
               prior table of fixed-rung (T_v, T_l) means (prior = list indexed by rung; measured offline, e.g. another job).
  jt="prior_any": reference only -- the jump goes to the rung with the highest prior J (not one of the proposed schemes).
  alt=True   : (3) if the jump probe fails, or the first probe after a successful jump fails, the next probe (still subject to every
               existing gate) is the other ladder end; once per weight change.
With jt="end", alt=False, ES6 makes the same decisions as ES5 (checked in bwa_g2c_replay.py).
"""
import math, statistics as st



class ES6:
    def __init__(self, n, P=4, sig=0.02, margin=None, beta_d=1.0, bmax=128, eps=0.001, wtol=0.0, bmode="all", jump=None, cool=False, lag=False, lossmem=False, backoff=True, gate=True, bdir=True, rprop=False, seq=False, sig_online=False, hk=4.0, pmax=8, origin=0, far=False, jt="end", prior=None, alt=False):
        self.jt, self.prior, self.alt = jt, prior, alt; self.jprobe = self.jland = self.altnext = self.altdone = False; self.jend = None; self.alts = 0
        self.n, self.P, self.beta_d, self.bmax, self.eps, self.wtol = n, P, beta_d, bmax, eps, wtol
        self.m = margin if margin is not None else 3 * sig / math.sqrt(P)
        self.o = origin; self.far = far; self.farnext = False; self.ftried = set(); self.hist = {}; self.fars = 0
        self.i = origin; self.cand = None; self.dirn = -1; self.step = 1; self.acc_cur = []; self.acc_c = []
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
            self.fails = 0; self.backoff = 1; self.wait = 0; self.step = 1; self.jnext = False; self.cdu = {}; self.cd = {}; self.farnext = False; self.ftried = set(); self.hist = {}
            self.jprobe = self.jland = self.altnext = self.altdone = False; self.jend = None
            if self.jump is not None:
                if w[0] * self.beta_d >= self.jump * w[1]: self.jnext = True
                elif w[1] >= self.jump * w[0] * self.beta_d and self.i != self.o: self.i = self.o; self.dirn = -1
        self.cur = self.cand if self.cand is not None else self.i
        return self.cur

    def sigJ(self, w):
        if not self.sigon or self.wn < 2: return None
        return math.sqrt(w[0] ** 2 * self.wsv / (self.wn - 1) + w[1] ** 2 * self.wsl / (self.wn - 1))

    def observe(self, w, mv, ml):
        w = self.lastw if self.wtol > 0 else w                  # with a tolerance, J uses the weights frozen at the last change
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
            self.acc_cur.append(meas)
            if self.eps is not None and self.i != self.o and self.ni >= self.NI0 and self.B < 0:
                self.i = self.o; self.acc_cur = []; self.step = 1; self.dirn = -1; self.wait = self.backoff
                self.backoff = min(2 * self.backoff, self.bmax); self.resets += 1; return
            if len(self.acc_cur) >= P:
                self.acc_cur = self.acc_cur[-P:]
                if self.wait > 0 and self.use_backoff: self.wait -= 1; return
                if self.gate and self.i == self.o and w[0] * self.beta_d < w[1] / 2: return
                if self.eps is not None and (self.ni < self.NI0 or self.B < 0): return
                jmp = self.jnext and self.i == self.o
                alt_now = False
                if jmp: nxt = self._jtarget()
                elif self.alt and self.altnext and self.jend is not None:
                    nxt = 0 if self.jend == n - 1 else n - 1; alt_now = True
                elif self.far and self.farnext:
                    nxt = self._far_target()
                else:
                    nxt = max(0, min(n - 1, self.i + self.dirn * self.step))
                    if nxt == self.i: self.dirn = -self.dirn; self.step = 1; nxt = max(0, min(n - 1, self.i + self.dirn))
                if nxt == self.i: return
                if self.cool and nxt != self.o and self.cdu.get(nxt, -1) > self.t: return
                if self.lossmem and self.B < self.lm.get(nxt, 0.0): return
                if jmp: self.jnext = False; self.jprobe = True; self.jend = nxt
                if alt_now: self.altnext = False; self.altdone = True; self.alts += 1
                if self.far and self.farnext: self.farnext = False; self.fars += 1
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
                self.hist[self.cand] = st.mean(self.acc_c)
                if self.acc_cur: self.hist[self.i] = st.mean(self.acc_cur)
                if self.seq: d = (2 * m if self.S > h else (-2 * m if self.S < -h else 0.0))
                if abort: self.aborts += 1; d = -9
                self.decide_w.append(len(self.acc_c))
                okp = d > m
                if self.jprobe:
                    self.jprobe = False
                    if okp: self.jland = True
                    elif self.alt and not self.altdone: self.altnext = True
                elif self.jland:
                    self.jland = False
                    if not okp and self.alt and not self.altdone and self.i == self.jend: self.altnext = True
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
                elif d >= -m and abs(self.cand - self.i) < n - 1 and 0 < self.cand < n - 1 and self.cand != self.o:
                    self.step = 2 * abs(self.cand - self.i)
                else:
                    if self.lossmem: self.lm[self.cand] = max(self.lm.get(self.cand, 0.0), self.wl)
                    if self.cool and self.cand != self.o:
                        self.cd[self.cand] = 2 * self.cd.get(self.cand, P // 2); self.cdu[self.cand] = self.t + self.cd[self.cand]
                    self.dirn = -1 if self.cand > self.i else 1; self.step = 1; self.fails += 1
                    if self.fails >= 2 or self.i == self.o or self.i == 0 or self.i == n - 1:
                        if self.far: self.farnext = True
                        self.wait = self.backoff; self.backoff = min(2 * self.backoff, self.bmax); self.fails = 0
                self.cand = None

    def _far_target(self):
        """(c) far jump: the rung farthest from the current one not yet far-probed under these weights; once all are tried, the best
        rung seen so far (by its last measured mean J) other than the current one."""
        cand = [r for r in range(self.n) if r != self.i and r not in self.ftried]
        if cand:
            r = max(cand, key=lambda x: (abs(x - self.i), x)); self.ftried.add(r); return r
        h = {r: j for r, j in self.hist.items() if r != self.i}
        return max(h, key=h.get) if h else self.i

    def _jtarget(self):
        n = self.n
        if self.jt == "end" or self.prior is None: return n - 1
        w = self.lastw; J = lambda r: w[0] * self.prior[r][0] + w[1] * self.prior[r][1]
        if self.jt == "prior": return max((n - 1, 0), key=J)          # tie -> n-1 (ES5 behaviour)
        return max((r for r in range(n) if r != self.o), key=J)
