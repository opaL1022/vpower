"""bwa_model.py -- BWA G0 (pd/BWA_PLAN.md §3, §7): offline response curves built from the partition-harness microbenches
962035 (yk9: token-bucket stream pressurer, caps inf..0.5 TB/s) and 962527 (yk10 E1: real fused_moe pressurer limited by SM count,
plus a same-job stream curve). Pure python (no numpy). 2026-12-04.

What a "pair" is: one victim kernel class (decode side: s8x4 / v6_128 / moe_128) x one pressurer class (prefill side: stream / pmoe).
For each pair we know, per measured actuator setting a (cap or SM count), from the victim's OWN arm (3-rep medians):
  y(a)   = victim on/alone (GB/s ratio, raw clock)            -> decode progress T_D in the overlap, normalised to alone
  x(a)   = pressurer in-arm GB/s (stream: exact bytes; pmoe: NCU bytes)
  tp(a)  = pressurer progress in the overlap, normalised to the pressurer running alone at full rate
           (stream: x / alone GB/s of the unlimited kernel; pmoe: alone time of pm92 / in-arm time of pmK)
Forward curve (cap the PRESSURER): piecewise-linear in x through the measured points plus the anchor (x=0, y=1, tp=0).
Reverse curve (cap the DECODE side) -- NOT MEASURED anywhere: linear between the two measured endpoints
  (decode rate = its free in-arm rate, pressurer at its free rate) and (decode rate 0, pressurer at its alone rate).  [inferred]
Uncertainty sigma(phi): rep spread (noise floor) + a gap term that grows with the distance (in x) to the nearest measured point,
  and is large on the whole reverse side (no data).
Decision variable: the pressurer's overlap share phi = x_P / (x_P + x_D), x_D = decode GB/s. phi_free = share with no cap.
  phi < phi_free -> cap the pressurer; phi > phi_free -> cap the decode side; phi = phi_free -> no cap (the origin, BWA §4).
"""
import json, math, os, re, statistics as st

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
W_BYTES = 603979776


def _load(path):
    return [json.loads(l) for l in open(path)]


def _med(xs):
    xs = [x for x in xs if x is not None]
    return st.median(xs) if xs else None


def _rng(xs):
    xs = [x for x in xs if x is not None]
    return (max(xs) - min(xs)) if len(xs) > 1 else 0.0


def _arms(R):
    A = {}
    for r in R:
        if r.get("kind") == "arm" and r.get("rep", -1) >= 0:
            A.setdefault((r["victim"], r["load"]), {})[r["rep"]] = r
    return A


def _alpha_ncu(d):
    try:
        t = open(os.path.join(d, "ypm_an.txt")).read()
        return float(re.search(r"alpha = ([0-9.]+)", t).group(1))
    except Exception:
        return None


def load_points(job):
    """Return {(victim, pclass): dict(points=[(a, x, y, tp, spread_y)], v_alone, p_alone, src)} for one job dir."""
    d = os.path.join(ROOT, "results", "yld", job)
    f = os.path.join(d, "yrl.jsonl") if os.path.exists(os.path.join(d, "yrl.jsonl")) else os.path.join(d, "ypm.jsonl")
    A = _arms(_load(f))
    reps = sorted({r for v in A.values() for r in v})
    alpha = _alpha_ncu(d) or 1.0
    out = {}
    loads = sorted({l for (_, l) in A})
    stream = [l for l in loads if l == "inf" or re.fullmatch(r"c\d{4}", l)]
    pm = sorted([l for l in loads if l.startswith("pm")], key=lambda s: -int(s[2:]))
    for v in ("s8x4", "v6_128", "moe_128"):
        if (v, "none") not in A:
            continue
        valone = _med([A[(v, "none")][r].get("GBs_all") for r in reps])
        for pclass, ll in (("stream", stream), ("pmoe", pm)):
            if not ll:
                continue
            if pclass == "stream":
                p_alone = _med([A[("none", "inf")][r]["load_GBs_in_arm"] for r in reps])
            else:
                t92 = _med([A[("none", "pm92")][r]["pre_call_us"] for r in reps])
                p_alone = alpha * W_BYTES / (t92 * 1e-6) / 1e9
            pts = []
            for l in ll:
                ys, xs = [], []
                for r in reps:
                    a_, b_ = A[(v, "none")].get(r), A.get((v, l), {}).get(r)
                    if not a_ or not b_ or not b_.get("us_on"):
                        continue
                    ys.append(a_["us_all"] / b_["us_on"])
                    xs.append(b_["load_GBs_in_arm"] if pclass == "stream" else alpha * W_BYTES / (b_["pre_call_us"] * 1e-6) / 1e9)
                if not ys:
                    continue
                y, x = _med(ys), _med(xs)
                pts.append((l, x, y, x / p_alone, _rng(ys)))
            out[(v, pclass)] = dict(points=pts, v_alone=valone, p_alone=p_alone, src=job)
    return out


class Pair:
    """Response model for one (victim, pressurer-class) pair. All progress values are normalised to 'alone'."""

    def __init__(self, rec, noise=0.005, gap_sig=0.08, rev_sig=0.10):
        self.name = rec.get("name", "?")
        P = sorted(rec["points"], key=lambda p: p[1])
        self.v_alone, self.p_alone = rec["v_alone"], rec["p_alone"]
        free = next(p for p in P if p[0] in ("inf", "pm92"))
        self.x_free, self.y_free, self.tp_free = free[1], free[2], free[3]
        # forward knots (x ascending), anchored at (0, 1, 0); only points with x <= x_free (cap binds below the free rate)
        self.fx = [0.0] + [p[1] for p in P if p[1] <= self.x_free + 1e-9]
        self.fy = [1.0] + [p[2] for p in P if p[1] <= self.x_free + 1e-9]
        self.ftp = [0.0] + [p[3] for p in P if p[1] <= self.x_free + 1e-9]
        self.noise = max(noise, max([p[4] for p in P] + [0.0]))
        self.gap_sig, self.rev_sig = gap_sig, rev_sig
        self.xd_free = self.y_free * self.v_alone                       # decode GB/s at the origin
        self.phi_free = self.x_free / (self.x_free + self.xd_free)
        self.discrete = rec.get("discrete", False)

    @staticmethod
    def _interp(xs, ys, x):
        if x <= xs[0]:
            return ys[0]
        for i in range(1, len(xs)):
            if x <= xs[i]:
                t = (x - xs[i - 1]) / (xs[i] - xs[i - 1])
                return ys[i - 1] + t * (ys[i] - ys[i - 1])
        return ys[-1]

    def fwd(self, xp):
        """Pressurer capped to in-arm xp GB/s (<= x_free). Returns (T_D, T_P)."""
        xp = max(0.0, min(xp, self.x_free))
        return self._interp(self.fx, self.fy, xp), self._interp(self.fx, self.ftp, xp)

    def rev(self, xd):
        """Decode capped to xd GB/s (<= xd_free). [inferred] pressurer progress linear between (xd_free, tp_free) and (0, 1)."""
        xd = max(0.0, min(xd, self.xd_free))
        tp = 1.0 + (self.tp_free - 1.0) * (xd / self.xd_free)
        return xd / self.v_alone, tp

    def at_phi(self, phi):
        """Steady overlap progress (T_D, T_P) and the binding cap for share phi of the pressurer.
        Borrowing: a capped side may use whatever the other side leaves; with only two tenants and a monotone curve this means
        the cap is the share of the realised total, solved by bisection on x."""
        if abs(phi - self.phi_free) < 1e-9:
            return self.y_free, self.tp_free, ("none", None)
        if phi < self.phi_free:                                      # cap the pressurer: find xp with xp/(xp + xd(xp)) = phi
            lo, hi = 0.0, self.x_free
            for _ in range(60):
                m = 0.5 * (lo + hi); td, _ = self.fwd(m); s = m / (m + td * self.v_alone)
                lo, hi = (m, hi) if s < phi else (lo, m)
            td, tp = self.fwd(lo)
            return td, tp, ("P", lo)
        lo, hi = 0.0, self.xd_free                                   # cap decode: xd with xp(xd)/(xp + xd) = phi
        for _ in range(60):
            m = 0.5 * (lo + hi); _, tp = self.rev(m); xp = tp * self.p_alone; s = xp / (xp + m)
            lo, hi = (lo, m) if s < phi else (m, hi)
        td, tp = self.rev(hi)
        return td, tp, ("D", hi)

    def sigma(self, phi):
        """Model uncertainty of (T_D, T_P) at phi: noise floor + gap term (fraction of x_free to the nearest knot) or reverse-side term."""
        if abs(phi - self.phi_free) < 1e-9:
            return self.noise
        _, _, (side, cap) = self.at_phi(phi)
        if side == "P":
            dist = min(abs(cap - k) for k in self.fx[1:]) / self.x_free
            return self.noise + self.gap_sig * dist / 0.5
        return self.noise + self.rev_sig * abs(phi - self.phi_free) / max(1e-6, 1 - self.phi_free)

    def table(self):
        rows = []
        for x, y, tp in zip(self.fx, self.fy, self.ftp):
            rows.append((x, y, tp, x / (x + y * self.v_alone) if x + y > 0 else 0))
        return rows


def build(prior_job="yk9_962035", truth_job="yk10_962527"):
    """Return (truth, prior): dicts name -> Pair. Truth = 962527 (same job for stream and pmoe); prior = 962035 stream curves
    (the controller's model, cross-job / cross-node) for stream pairs, and the 962527 pmoe curve itself for pmoe pairs."""
    T = load_points(truth_job); P0 = load_points(prior_job)
    truth, prior = {}, {}
    for (v, pc), rec in T.items():
        nm = f"{v}|{pc}"; rec = dict(rec, name=nm, discrete=(pc == "pmoe"))
        truth[nm] = Pair(rec)
        pr = P0.get((v, pc))
        prior[nm] = Pair(dict(pr, name=nm)) if pr else Pair(rec)
    return truth, prior


if __name__ == "__main__":
    truth, prior = build()
    for nm, p in truth.items():
        q = prior[nm]
        print(f"== {nm}: v_alone {p.v_alone:,.0f} GB/s, p_alone {p.p_alone:,.0f} GB/s, free x {p.x_free:,.0f}, y {p.y_free:.3f}, "
              f"tp {p.tp_free:.3f}, phi_free {p.phi_free:.3f} (prior {q.phi_free:.3f}), noise {p.noise:.3f}")
        for x, y, tp, ph in p.table():
            print(f"     x {x:7,.0f}  T_D {y:.3f}  T_P {tp:.3f}  phi {ph:.3f}")
