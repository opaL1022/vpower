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


def run(pair_truth, pair_prior, obj, wtraj, ctrl, seed, kappa=0.0, oracle_phi=None, g=0.3, g_fb=0.02, dither=0.01, kconf=2.0, mode="step"):
    rng = random.Random(seed)
    T = table(pair_truth); f = T.f; noise = pair_truth.noise
    def world(phi):
        q, td, tp, s, side, cap = T.get(phi)
        return q, td + rng.gauss(0, noise), tp + rng.gauss(0, noise), side
    # observe the origin once (the first window runs uncapped for every controller)
    _, d0, p0, _ = world(f)
    M = Model(pair_prior, (f, d0, p0)); G = M.grid(f)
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
        elif ctrl == "v1":
            jf = Jof(obj, w, *M.pred(f)[:2]); best, bl = f, 0.0
            for side in ("P", "D"):
                for cap in LADDER:
                    q = T.cap_phi(side, cap)
                    if q is None:
                        continue
                    td, tp, s = M.pred(q); l = Jof(obj, w, td, tp) - jf - kconf * sigJ(obj, w, td, tp, s)
                    if l > bl:
                        best, bl = q, l
            if pair_truth.discrete:                     # SM-count side: candidates are the knots
                for q in T.phis:
                    if T.v[q][3] == "P":
                        td, tp, s = M.pred(q); l = Jof(obj, w, td, tp) - jf - kconf * sigJ(obj, w, td, tp, s)
                        if l > bl:
                            best, bl = q, l
            ap = best
        else:  # v2
            star = max(G, key=lambda q: Jof(obj, w, *M.pred(q)[:2]))
            s_star = M.pred(star)[2]
            shrink = 1.0 / (1.0 + kappa * (s_star / 0.05) ** 2)
            if mode == "step":                              # BWA_PLAN §4 step 3: gamma_eff = gamma / (1 + kappa sigma^2)
                phi = phi + g * shrink * (star - phi)
            else:                                           # post-hoc variant (not in the plan): shrink the TARGET toward phi_free
                phi = phi + g * ((f + shrink * (star - f)) - phi)
            if len(gbuf) >= 4:
                gh = st.mean(gbuf[-4:]); phi += g_fb * gh / (1.0 + kappa * (M.pred(phi)[2] / 0.05) ** 2)
            phi = min(max(phi, G[0]), G[-1])
            ap = phi
            sgn = 0
            if surplus > 0.0 and abs(phi - f) > 1e-3:       # conservative budget: dither only while ahead of the free estimate
                sgn = 1 if k % 2 == 0 else -1; ap = phi + sgn * dither
        q, td, tp, side = world(ap)
        J = Jof(obj, w, td, tp); Js.append(J)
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
    return Js, at0 / len(wtraj), phis


def summarize(obj, wtraj, Jc, Jf):
    if obj == "lin":
        return sum(Jc) / sum(Jf) - 1
    return math.exp((sum(Jc) - sum(Jf)) / sum(w[0] + w[1] for w in wtraj)) - 1


def oracle(pair, obj, wtraj):
    T = table(pair)
    best, bj = None, -1e18
    for q in T.phis:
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


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, default=5); ap.add_argument("--kappa", type=float, default=4.0)
    a = ap.parse_args()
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
