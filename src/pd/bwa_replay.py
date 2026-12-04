"""bwa_replay.py -- BWA G0 offline replay (pd/BWA_PLAN.md §4 v2 continuous share controller, §4b v1 threshold control arm).
Validates DECISION LOGIC only: the curves come from the partition harness (962035 / 962527, see bwa_model.py), not from the
whole-card pd_prio_go configuration, and the reverse direction (capping the decode side) is an assumed curve. 2026-12-04.

World: every window (5 ms) both tenants overlap; the true progress (T_D, T_P) at share phi comes from the TRUTH curves (962527,
same job) plus Gaussian observation noise (the pair's rep-spread noise floor). The controller's MODEL is the PRIOR curves
(962035 stream curves, cross-job / cross-node, for stream pairs; the 962527 curve itself for pmoe pairs), anchored at the
observed no-cap point (BWA §3.3: the model only predicts the change from the origin).

Objectives (switch, both reported):  log : J = w_D ln T_D + w_P ln T_P  (BWA §4 v2)      lin : J = w_D T_D + w_P T_P  (BWA §2)
Weight trajectories (2 s): eq (1,1), Dhi (1,0.2), Phi (0.2,1), sw50 / sw200 (Dhi <-> Phi every 50 / 200 ms).
Controllers:
  free   : never caps (= baseline pd_prio_go).
  v2     : phi <- phi + g_eff * (phi* - phi) [feedforward: phi* = argmax of the anchored model J]
                + g_fb * grad_hat [extremum-seeking dither, +-a, paid only from the cumulative surplus (conservative budget)],
           g_eff = g / (1 + kappa * sigma(phi*)^2 / s0^2); kappa in {0, KAPPA}.
  v1     : per window, LCB(dJ) = dJ_hat - k * sigma_J over the cap ladder (3.2/2.4/1.8/1.4/1.1/0.8/0.5 TB/s on either side);
           the best positive LCB is applied, else no cap.
  oracle : best FIXED phi over the trajectory, chosen ex post with the truth curves (no noise).
Reported per cell: J vs free (lin: ratio of sums - 1; log: exp(dJ / sum w) - 1 = weighted geometric-mean progress change),
J vs oracle, fraction of windows at the origin (no cap), and for eq the steady phi (last half) - phi_free.
usage: python bwa_replay.py [--seed N] [--kappa K]
"""
import argparse, bisect, math, random, statistics as st
from bwa_model import build

WIN_MS, DUR_MS = 5.0, 2000.0
NW = int(DUR_MS / WIN_MS)
LADDER = [3200, 2400, 1800, 1400, 1100, 800, 500]


def traj(kind):
    D, P = (1.0, 0.2), (0.2, 1.0)
    if kind == "eq":
        return [(1.0, 1.0)] * NW
    if kind == "Dhi":
        return [D] * NW
    if kind == "Phi":
        return [P] * NW
    per = int((50 if kind == "sw50" else 200) / WIN_MS)
    return [D if (k // per) % 2 == 0 else P for k in range(NW)]


_TC = {}
def table(pair):
    if id(pair) not in _TC: _TC[id(pair)] = Table(pair)
    return _TC[id(pair)]


class Table:
    """phi grid -> (T_D, T_P, sigma, side, cap) for one Pair. Forward side of a discrete (pmoe / SM-count) pair: knots only."""

    def __init__(self, pair):
        self.p = pair; self.f = pair.phi_free
        pts = {}
        if pair.discrete:
            for x in pair.fx[1:]:
                td, tp = pair.fwd(x); ph = x / (x + td * pair.v_alone)
                if ph < self.f - 1e-6:
                    pts[round(ph, 6)] = (td, tp, pair.sigma(ph), "P", x)
        else:
            k = 0.01
            while k < self.f - 1e-4:
                td, tp, (s, c) = pair.at_phi(k); pts[round(k, 6)] = (td, tp, pair.sigma(k), s, c); k += 0.0025
        pts[round(self.f, 6)] = (pair.y_free, pair.tp_free, pair.noise, "none", None)
        k = self.f + 0.0025
        while k < 0.99:
            td, tp, (s, c) = pair.at_phi(k); pts[round(k, 6)] = (td, tp, pair.sigma(k), s, c); k += 0.0025
        self.phis = sorted(pts); self.v = pts

    def near(self, phi):
        i = bisect.bisect_left(self.phis, phi)
        if i <= 0: return self.phis[0]
        if i >= len(self.phis): return self.phis[-1]
        a_, b_ = self.phis[i - 1], self.phis[i]
        return a_ if phi - a_ <= b_ - phi else b_

    def get(self, phi):
        q = self.near(phi); return (q,) + self.v[q]

    def cap_phi(self, side, cap):
        """phi realised by a ladder cap on `side` (None if the cap does not bind)."""
        best = None
        for q in self.phis:
            s, c = self.v[q][3], self.v[q][4]
            if s == side and c is not None and abs(c - cap) < (60 if not self.p.discrete else 1e9):
                if best is None or abs(c - cap) < abs(self.v[best][4] - cap):
                    best = q
        return best


def Jof(obj, w, td, tp):
    td, tp = max(td, 1e-6), max(tp, 1e-6)
    return (w[0] * math.log(td) + w[1] * math.log(tp)) if obj == "log" else (w[0] * td + w[1] * tp)


def sigJ(obj, w, td, tp, s):
    return math.hypot(w[0] * s / max(td, 1e-6), w[1] * s / max(tp, 1e-6)) if obj == "log" else math.hypot(w[0], w[1]) * s


class Model:
    """Controller's model: prior table shifted so its origin sits on the observed truth origin, anchored in level as well."""

    def __init__(self, prior, truth_free_obs):
        self.t = table(prior); self.shift = prior.phi_free
        self.obs = truth_free_obs                           # (phi_free, T_D, T_P) observed with no cap
        self.c = {}

    def pred(self, phi):
        q = self.t.near(phi - self.obs[0] + self.shift)
        if q not in self.c: self.c[q] = self._pred(phi)
        return self.c[q]

    def _pred(self, phi):
        f0, d0, p0 = self.obs
        q, td, tp, s, side, cap = self.t.get(phi - f0 + self.shift)
        _, td0, tp0, _, _, _ = self.t.get(self.shift)
        return d0 + (td - td0), p0 + (tp - tp0), s

    def grid(self, f0):
        return [q - self.shift + f0 for q in self.t.phis]


def run(pair_truth, pair_prior, obj, wtraj, ctrl, seed, kappa=0.0, oracle_phi=None, g=0.3, g_fb=0.02, dither=0.01, kconf=2.0, mode="step", rho=None, stats=None, simple_gain=1.0, simple_floor=0.5):
    """rho: BWA_PLAN §4 v2.1 anti-starvation constraint T_i >= rho * T_i(phi_free) (model-predicted); None = unconstrained.
    stats (dict) receives n_bind = windows where the constraint changed the feedforward target, and min T ratios vs free."""
    rng = random.Random(seed)
    T = table(pair_truth); f = T.f; noise = pair_truth.noise
    def world(phi):
        q, td, tp, s, side, cap = T.get(phi)
        return q, td + rng.gauss(0, noise), tp + rng.gauss(0, noise), side
    # observe the origin once (the first window runs uncapped for every controller)
    _, d0, p0, _ = world(f)
    M = Model(pair_prior, (f, d0, p0)); G = M.grid(f)
    if rho is not None:
        fd, fp = M.pred(f)[:2]
        def feas(q):
            td_, tp_ = M.pred(q)[:2]; return td_ >= rho * fd - 1e-9 and tp_ >= rho * fp - 1e-9
        GF = [q for q in G if feas(q)]
    else:
        feas = lambda q: True; GF = G
    nbind = 0; tmin = [9.0, 9.0]
    SC = Simple(pair_truth, pair_prior, T, gain=simple_gain, floor=simple_floor) if ctrl == "simple" else None
    phi = f; surplus = 0.0; Js, at0, phis = [], 0, []
    gbuf = []; last = None; sgn = 0; gbuf_w = None
    for k, w in enumerate(wtraj):
        if ctrl == "free":
            ap = f
        elif ctrl == "oracle":
            ap = oracle_phi
        elif ctrl == "bvmin":                               # Beaver-type on/off gate: in overlap press the pressurer to the lowest step
            ap = T.cap_phi("P", LADDER[-1]) if not pair_truth.discrete else min(q for q in T.phis if T.v[q][3] == "P")
        elif ctrl == "bvstop":                              # Beaver-type, full stop of the pressurer during overlap
            ap = T.phis[0]
        elif ctrl == "simple":
            ap = SC.step(w)
        elif ctrl == "v1":
            jf = Jof(obj, w, *M.pred(f)[:2]); best, bl = f, 0.0
            for side in ("P", "D"):
                for cap in LADDER:
                    q = T.cap_phi(side, cap)
                    if q is None:
                        continue
                    if not feas(q): continue
                    td, tp, s = M.pred(q); l = Jof(obj, w, td, tp) - jf - kconf * sigJ(obj, w, td, tp, s)
                    if l > bl:
                        best, bl = q, l
            if pair_truth.discrete:                     # SM-count side: candidates are the knots
                for q in T.phis:
                    if T.v[q][3] == "P" and feas(q):
                        td, tp, s = M.pred(q); l = Jof(obj, w, td, tp) - jf - kconf * sigJ(obj, w, td, tp, s)
                        if l > bl:
                            best, bl = q, l
            ap = best
        else:  # v2
            star = max(GF, key=lambda q: Jof(obj, w, *M.pred(q)[:2]))
            if rho is not None and star != max(G, key=lambda q: Jof(obj, w, *M.pred(q)[:2])):
                nbind += 1
            s_star = M.pred(star)[2]
            shrink = 1.0 / (1.0 + kappa * (s_star / 0.05) ** 2)
            if mode == "step":                              # BWA_PLAN §4 step 3: gamma_eff = gamma / (1 + kappa sigma^2)
                phi = phi + g * shrink * (star - phi)
            else:                                           # post-hoc variant (not in the plan): shrink the TARGET toward phi_free
                phi = phi + g * ((f + shrink * (star - f)) - phi)
            if len(gbuf) >= 4:
                gh = st.mean(gbuf[-4:]); phi += g_fb * gh / (1.0 + kappa * (M.pred(phi)[2] / 0.05) ** 2)
            phi = min(max(phi, G[0]), G[-1])
            if not feas(phi):
                phi = min(GF, key=lambda q: abs(q - phi))     # project the feedback-corrected phi back into the feasible set
            ap = phi
            sgn = 0
            if surplus > 0.0 and abs(phi - f) > 1e-3 and feas(phi + dither) and feas(phi - dither):   # budget + stay feasible
                sgn = 1 if k % 2 == 0 else -1; ap = phi + sgn * dither
        q, td, tp, side = world(ap)
        J = Jof(obj, w, td, tp); Js.append(J)
        if SC is not None: SC.observe(q, td, tp)
        _, ttd, ttp, _, _, _ = T.get(ap)
        tmin[0] = min(tmin[0], ttd / pair_truth.y_free); tmin[1] = min(tmin[1], ttp / pair_truth.tp_free)
        if ctrl == "v2":
            jfe = Jof(obj, w, *M.pred(f)[:2]); surplus += J - jfe
            if gbuf and gbuf_w != w:
                gbuf.clear()                                   # weights changed: old-regime gradients are stale
            gbuf_w = w
            if sgn == -1 and last is not None and last[0] == 1 and last[1] == w and abs(last[3] - phi) < 0.25 * dither:
                gbuf.append((last[2] - J) / (2 * dither))      # observed two-sided difference, only if phi held across the pair
            last = (sgn, w, J, phi) if sgn else None
        if side == "none":
            at0 += 1
        phis.append(q)
    if stats is not None:
        stats.update(n_bind=nbind, tmin_D=tmin[0], tmin_P=tmin[1])
    return Js, at0 / len(wtraj), phis


class Simple:
    """Single-parameter BWA controller (coordinator / user, 2026-12-04; BWA_PLAN §4 v3):
         T_i = min(1, c_i / d_i) * (1 - beta_i * B_j)
       d_i = demand GB/s (alone rate), c_i = own cap, B_j = the other side's delivered GB/s, beta_i = one scalar per tenant,
       fitted online by least squares through the origin of (1 - T_i) on B_j (prior: the PRIOR job's points as pseudo-observations).
       Moving 1 GB/s from j to i costs j  w_j / d_j  and gains i  w_i * beta_i  ->  ratio_j = (w_j / d_j) / (w_i * beta_i);
       c_j <- clip(c_j_eff * ratio_j ** gain, floor_j, inf), c_j_eff = current cap or (if uncapped) j's delivered rate;
       a cap >= j's free delivered rate means 'no cap'. At most one side is capped (the one with the smaller ratio < 1).
       floor_j = simple_floor * j's free delivered rate (replaces the log anti-starvation term).
       Here: D = decode-type victim, P = prefill-type pressurer; beta_D from the forward data, beta_P (D traffic hurting P) has no
       measurement in G0 and is taken from the assumed reverse curve's endpoints [inferred]."""

    def __init__(self, truth, prior, T, gain=1.0, floor=0.5):
        self.t, self.T, self.gain = truth, T, gain
        self.dP, self.dD = prior.p_alone, prior.v_alone
        self.xP0, self.xD0 = truth.x_free, truth.xd_free                  # delivered rates with no cap (observed at the origin)
        pts = [(x, 1 - y) for x, y in zip(prior.fx[1:], prior.fy[1:])]
        self.sxy = sum(x * z for x, z in pts); self.sxx = sum(x * x for x, z in pts)
        self.bP = (1 - prior.tp_free) / prior.xd_free                          # [inferred] reverse sensitivity
        self.cP = self.cD = None                                               # None = no cap
        self.fP, self.fD = floor * self.xP0, floor * self.xD0
        self.bind = 0

    @property
    def bD(self):
        return self.sxy / self.sxx

    def step(self, w):
        rP = (w[1] / self.dP) / (w[0] * self.bD)        # cap P (give its GB/s to D)
        rD = (w[0] / self.dD) / (w[1] * self.bP)        # cap D (give its GB/s to P)
        if rP < 1 and rP <= rD:
            self.cD = None; c0 = self.cP if self.cP is not None else self.xP0
            c = c0 * rP ** self.gain
            if c <= self.fP: c = self.fP; self.bind += 1
            self.cP = c if c < self.xP0 else None
        elif rD < 1:
            self.cP = None; c0 = self.cD if self.cD is not None else self.xD0
            c = c0 * rD ** self.gain
            if c <= self.fD: c = self.fD; self.bind += 1
            self.cD = c if c < self.xD0 else None
        else:                                            # ratio >= 1 on both sides: release multiplicatively, inf once above free
            if self.cP is not None:
                c = self.cP * min(1 / rP if rP < 1 else rP, 1e9) ** self.gain; self.cP = c if c < self.xP0 else None
            if self.cD is not None:
                c = self.cD * min(rD, 1e9) ** self.gain; self.cD = c if c < self.xD0 else None
        return self.phi()

    def phi(self):
        T = self.T
        if self.cP is not None:
            cand = [q for q in T.phis if T.v[q][3] == "P"]
            return min(cand, key=lambda q: abs(T.v[q][4] - self.cP)) if cand else T.f
        if self.cD is not None:
            cand = [q for q in T.phis if T.v[q][3] == "D"]
            return min(cand, key=lambda q: abs(T.v[q][4] - self.cD)) if cand else T.f
        return T.f

    def observe(self, q, td, tp):
        side, cap = self.T.v[q][3], self.T.v[q][4]
        if side == "D": return                  # D capped: 1 - T_D also contains its own min(1, c/d) factor -> not a beta_D sample
        xP = cap if side == "P" else (self.xP0 if side == "none" else tp * self.t.p_alone)
        self.sxy += xP * (1 - td); self.sxx += xP * xP                       # online regression through the origin


def summarize(obj, wtraj, Jc, Jf):
    if obj == "lin":
        return sum(Jc) / sum(Jf) - 1
    return math.exp((sum(Jc) - sum(Jf)) / sum(w[0] + w[1] for w in wtraj)) - 1


def oracle(pair, obj, wtraj, rho=None):
    T = table(pair)
    best, bj = None, -1e18
    for q in T.phis:
        if rho is not None and (T.v[q][0] < rho * pair.y_free or T.v[q][1] < rho * pair.tp_free): continue
        td, tp = T.v[q][0], T.v[q][1]
        j = sum(Jof(obj, w, td, tp) for w in wtraj)
        if j > bj:
            best, bj = q, j
    return best


def VARIANTS(kappa):
    # (controller, kappa, gamma, mode). v2 'step' = the plan (§4); g1 = pure feedforward (jump to phi* each window);
    # v2t = post-hoc variant: uncertainty shrinks the target toward phi_free instead of the step size.
    # bvmin / bvstop = Beaver-type on/off gate (arXiv 2610.02522; coordinator request 2026-12-04), direction fixed: protect decode.
    # 5th field = g_fb (extremum-seeking feedback gain); g_fb = 0 isolates the feedforward + sigma-step law.
    return [("oracle", 0, 0, "step", 0.02), ("bvmin", 0, 0, "step", 0.02), ("bvstop", 0, 0, "step", 0.02),
            ("v2", 0.0, 0.3, "step", 0.02), ("v2", kappa, 0.3, "step", 0.02), ("v2", 0.0, 1.0, "step", 0.02),
            ("v2", kappa, 1.0, "step", 0.02), ("v2", kappa, 1.0, "target", 0.02),
            ("v2", 0.0, 0.3, "step", 0.0), ("v2", kappa, 0.3, "step", 0.0), ("v2", kappa, 1.0, "step", 0.0), ("v1", 0, 0, "step", 0.02)]


def main_v21(a):
    """BWA_PLAN §4 v2.1: linear objective, anti-starvation constraint rho, pure feedforward (gamma 1, kappa 0) + dither correction."""
    truth, prior = build(); rho = a.rho; obj = "lin"
    TR = ["eq", "Dhi", "Phi", "sw50", "sw200"]
    V = [("oracle", "oracle (rho)", rho, 0.0), ("oracle", "oracle (none)", None, 0.0), ("v2", "v2.1", rho, 0.02), ("v2", "v2.1 fb0", rho, 0.0),
         ("v2", "v2 g1 unconstr", None, 0.02), ("v1", "v1 (rho)", rho, 0.0), ("bvmin", "bvmin", None, 0.0), ("bvstop", "bvstop", None, 0.0)]
    print(f"# BWA G0 v2.1 replay: objective lin, rho {rho}, {NW} windows x {WIN_MS} ms, seeds {a.seeds}")
    print("# cell: J vs free (%, median; min over seeds) | J vs oracle(rho) | frac uncapped | [eq] dphi | bind = windows where the constraint "
          "changed the feedforward target | min T_D, T_P over the run relative to free (truth)")
    lose = []
    for nm in truth:
        pt, pp = truth[nm], prior[nm]
        print(f"\n== {nm}  phi_free {pt.phi_free:.3f}")
        for tk in TR:
            wt = traj(tk); oq_c = oracle(pt, obj, wt, rho); oq_u = oracle(pt, obj, wt)
            for ctrl, lab, rr, gfb in V:
                rs = []
                for sd in range(a.seeds):
                    Jf, _, _ = run(pt, pp, obj, wt, "free", sd)
                    stt = {}
                    Jc, f0, ph = run(pt, pp, obj, wt, ctrl, sd, kappa=0.0, g=1.0, g_fb=gfb, rho=rr, stats=stt,
                                     oracle_phi=(oq_c if lab == "oracle (rho)" else oq_u))
                    Jo, _, _ = run(pt, pp, obj, wt, "oracle", sd, oracle_phi=oq_c)
                    rs.append((summarize(obj, wt, Jc, Jf), summarize(obj, wt, Jc, Jo), f0, st.mean(ph[NW // 2:]) - pt.phi_free,
                               stt.get("n_bind", 0) / NW, stt.get("tmin_D", 0), stt.get("tmin_P", 0)))
                m = [st.median([r[i] for r in rs]) for i in range(7)]; lo = min(r[0] for r in rs)
                if lo < -0.005 and ctrl != "oracle": lose.append((nm, tk, lab, lo))
                extra = f"  dphi {m[3]:+.3f}" if tk == "eq" else ""
                print(f"   {tk:5s} {lab:15s} vs free {m[0]*100:+6.2f}% (min {lo*100:+6.2f}%)  vs oracle(rho) {m[1]*100:+6.2f}%  uncapped {m[2]:.2f}"
                      f"{extra}  bind {m[4]:.2f}  minT D {m[5]:.2f} P {m[6]:.2f}")
    print("\n== cells below free by > 0.5% in some seed (controllers only)")
    for x in lose: print(f"   {x[0]} {x[1]} {x[2]}: {x[3]*100:+.2f}%")
    if not lose: print("   none")


def main_simple(a):
    truth, prior = build(); TR = ["eq", "Dhi", "Phi", "sw50", "sw200"]
    V = [("oracle", "oracle"), ("simple", "simple"), ("simple", "simple f.25"), ("v1", "v1"), ("bvmin", "bvmin"), ("bvstop", "bvstop")]
    print(f"# BWA G0 single-parameter controller replay: {NW} windows x {WIN_MS} ms, seeds {a.seeds}, gain {a.gain}, floor {a.floor} x free rate")
    print("# controller decides with the LINEAR value (w_i T_i); J reported for both objectives (lin primary, log for reference)")
    print("# oracle = best FIXED phi per cell, unconstrained (no floor) -> 'vs oracle' is not like-for-like for a floored controller;")
    print("# weights are exogenous trajectories here: the w = L/SLO feedback loop is NOT exercised by this replay")
    lose = []
    for nm in truth:
        pt, pp = truth[nm], prior[nm]
        sc = Simple(pt, pp, table(pt))
        print(f"\n== {nm}  phi_free {pt.phi_free:.3f}  beta_D(prior) {sc.bD:.3e}  d_P {sc.dP:,.0f}  beta_D*d_P {sc.bD * sc.dP:.2f}  "
              f"beta_P(inferred) {sc.bP:.3e}  d_D {sc.dD:,.0f}  beta_P*d_D {sc.bP * sc.dD:.2f}")
        for obj in ("lin", "log"):
            for tk in TR:
                wt = traj(tk); oq = oracle(pt, obj, wt)
                for ctrl, lab in V:
                    rs = []
                    for sd in range(a.seeds):
                        Jf, _, _ = run(pt, pp, obj, wt, "free", sd)
                        Jc, f0, ph = run(pt, pp, obj, wt, ctrl, sd, oracle_phi=oq, simple_gain=a.gain,
                                         simple_floor=(0.25 if lab.endswith("f.25") else a.floor))
                        Jo, _, _ = run(pt, pp, obj, wt, "oracle", sd, oracle_phi=oq)
                        rs.append((summarize(obj, wt, Jc, Jf), summarize(obj, wt, Jc, Jo), f0, st.mean(ph[NW // 2:]) - pt.phi_free))
                    m = [st.median([r[i] for r in rs]) for i in range(4)]; lo = min(r[0] for r in rs)
                    if lo < -0.005 and ctrl != "oracle": lose.append((obj, nm, tk, lab, lo))
                    extra = f"  dphi {m[3]:+.3f}" if tk == "eq" else ""
                    print(f"   {obj} {tk:5s} {lab:11s} vs free {m[0]*100:+6.2f}% (min {lo*100:+6.2f}%)  vs oracle {m[1]*100:+6.2f}%  uncapped {m[2]:.2f}{extra}")
    print("\n== cells below free by > 0.5% in some seed")
    for x in lose: print(f"   {x}")
    if not lose: print("   none")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--simple", action="store_true"); ap.add_argument("--gain", type=float, default=1.0)
    ap.add_argument("--floor", type=float, default=0.5); ap.add_argument("--seeds", type=int, default=5); ap.add_argument("--kappa", type=float, default=4.0)
    ap.add_argument("--v21", action="store_true"); ap.add_argument("--rho", type=float, default=0.5)
    a = ap.parse_args()
    if a.v21:
        return main_v21(a)
    if a.simple:
        return main_simple(a)
    truth, prior = build()
    TR = ["eq", "Dhi", "Phi", "sw50", "sw200"]
    print(f"# BWA G0 replay: {NW} windows x {WIN_MS} ms; seeds {a.seeds}; kappa {{0, {a.kappa}}}; noise = pair rep spread")
    print("# cell: J vs free (%) | J vs oracle (%) | frac windows uncapped | [eq only] steady phi - phi_free")
    worst = {}
    for obj in ("lin", "log"):
        print(f"\n######## objective {obj}")
        for nm in truth:
            pt, pp = truth[nm], prior[nm]
            print(f"\n== {nm}  phi_free {pt.phi_free:.3f}  ({'SM-count, discrete' if pt.discrete else 'token bucket, continuous'} on the P side)")
            for tk in TR:
                wt = traj(tk)
                oq = oracle(pt, obj, wt)
                rows = []
                for ctrl, kap, gg, md_, gfb in VARIANTS(a.kappa):
                    rs = []
                    for sd in range(a.seeds):
                        Jf, _, _ = run(pt, pp, obj, wt, "free", sd)
                        Jc, f0, ph = run(pt, pp, obj, wt, ctrl, sd, kappa=kap, oracle_phi=oq, g=gg, mode=md_, g_fb=gfb)
                        Jo, _, _ = run(pt, pp, obj, wt, "oracle", sd, oracle_phi=oq)
                        rs.append((summarize(obj, wt, Jc, Jf), summarize(obj, wt, Jc, Jo), f0, st.mean(ph[NW // 2:]) - pt.phi_free))
                    m = [st.median([r[i] for r in rs]) for i in range(4)]
                    lo = min(r[0] for r in rs)
                    lab = ctrl if ctrl != "v2" else ((f"v2 g{gg:g} k{kap:g}" if md_ == "step" else f"v2t g{gg:g} k{kap:g}") + ("" if gfb else " fb0"))
                    worst[(obj, nm, tk, lab)] = lo
                    extra = f"  dphi {m[3]:+.3f}" if tk == "eq" else ""
                    rows.append(f"   {tk:5s} {lab:17s} vs free {m[0]*100:+6.2f}% (min {lo*100:+6.2f}%)  vs oracle {m[1]*100:+6.2f}%  uncapped {m[2]:.2f}{extra}")
                rows[0] = rows[0] + f"  [oracle phi {oq:.3f}]"
                print("\n".join(rows))
    print("\n== cells where a controller is below 'free' by more than 0.5% in some seed (G0 gate: J must not be below free)")
    bad = [(k, v) for k, v in worst.items() if v < -0.005 and k[3] != "oracle"]
    for k, v in bad:
        print(f"   {k}: min {v*100:+.2f}%")
    if not bad:
        print("   none")


if __name__ == "__main__":
    main()
