"""bwa_es_replay.py -- BWA v4 (2026-12-04 night): "maximise J, never below contention" controller, offline replay on measured
whole-card response tables (970667 and the G1b job). BWA_PLAN §4 v4.

Truth per pair = measured (T_victim, T_load) at each pressurer setting (median of reps; T_load normalised by the family's unpaced
alone rate), linearly interpolated in log(cap) between measured settings (truth only; the controller never sees the table).
Controller v4 (single variable = the pressurer cap, multiplicative ladder, starting at inf = contention):
  - every P windows it holds a setting; J is computed by the controller from the measured T's with ITS CURRENT weights
    (J = w_v T_v + w_l T_l), so a weight change does not bias the comparison;
  - extremum seeking: try the neighbouring rung (cap x r or / r), hold it P windows, keep it only if mean J there exceeds mean J at
    the current rung by > margin (uphill only -> never accepts a step that looks worse than where it came from); otherwise go back
    and flip the probing direction;
  - the beta-linear model only gives the first probing direction after a weight change: probe down (cap) first if
    w_v * beta_v * d_l > w_l (gain per GB/s taken from the pressurer > its loss), else probe up (towards inf);
  - at inf with "probe up" there is nothing to probe: it re-probes down every K holds (exploration costs at most one P-window
    hold at the next rung, paid only if J there is measured worse).
Noise: each window's measured T's get Gaussian noise (sigma_T per window, default 0.02; per-rep spreads in 970667 are <= 0.01 on
P-window means). Oracle = best FIXED setting per cell (ex post, true table). Reported: % vs contention (J sum over the run) and vs oracle.
usage: python bwa_es_replay.py RESULT_DIR [RESULT_DIR ...] [--seeds 5]"""
import argparse, json, math, random, statistics as st, sys
from collections import defaultdict
ALPHA = 1.554


def tables(d):
    R = [json.loads(l) for l in open(f"{d}/ybw.jsonl")]
    A = defaultdict(dict)
    for r in R:
        if r.get("kind") == "arm" and r.get("rep", -1) >= 0: A[(r["victim"], r["load"])][r["rep"]] = r
    reps = sorted({k for v in A.values() for k in v})
    def lg(v, l, rp):
        b = A[(v, l)].get(rp)
        return b["load_GBs_in_arm"] * (ALPHA if l.startswith("pm") else 1.0) if b and b.get("load_GBs_in_arm") else None
    out = {}
    for (v, l) in list(A):
        if v in ("none", "spin", "clk", "s8x4@ref") or l == "none": continue
        if l.startswith("c") and l[1:].isdigit(): fam, cap = "stream", float(l[1:])
        elif l == "inf": fam, cap = "stream", math.inf
        elif l == "pmoe": fam, cap = "pmoe", math.inf
        elif l.startswith("pm") and l[2:].isdigit(): fam, cap = "pmoe", float(l[2:]) / 100.0      # fraction of pmoe alone
        else: continue
        base = "inf" if fam == "stream" else "pmoe"
        tv, tl = [], []
        for rp in reps:
            a, b = A[(v, "none")].get(rp), A[(v, l)].get(rp)
            x, x0 = lg(v, l, rp), lg("none", base, rp)
            if a and b and b.get("us_on") and x and x0: tv.append(a["us_all"] / b["us_on"]); tl.append(x / x0)
        if tv: out.setdefault((v, fam), {})[cap] = (st.median(tv), st.median(tl))
    return out


class Truth:
    def __init__(self, pts, fam):
        self.fam = fam
        ks = sorted(pts, key=lambda c: -c if c != math.inf else -1e18)       # inf first, then descending caps
        self.ladder = ks; self.p = pts
    def at(self, i):
        return self.p[self.ladder[i]]


def traj(kind, n):
    if kind == "eq": return [(1.0, 1.0)] * n
    if kind == "Dhi": return [(1.0, 0.2)] * n
    if kind == "Phi": return [(0.2, 1.0)] * n
    per = 10 if kind == "sw50" else 40
    return [((1.0, 0.2) if (k // per) % 2 == 0 else (0.2, 1.0)) for k in range(n)]


def J(w, t): return w[0] * t[0] + w[1] * t[1]


def run(T, wt, ctrl, seed, sig=0.02, P=4, margin=None, beta_d=1.0, fixed=0, bmax=128, eps=None, stats=None):
    """v4 extremum seeking on the cap ladder (index 0 = inf, then caps descending). Each probe holds the candidate up to P windows
    and compares mean J (controller's own current weights) with the last P windows at the current setting:
      - uphill by > margin: move there, keep direction and step;
      - inconclusive (|diff| <= margin): stay, double the step (multiplicative step on the cap) and probe again the same way;
      - downhill by > margin: stay, flip direction, step back to 1; after two failures wait `backoff` holds (doubling up to bmax).
    v4.1 (eps not None) adds the conservative budget that makes the lower bound hold by construction:
      B = sum over windows of [J(w, T_meas) - J(w, T_inf)] + eps * J(w, T_inf),
      T_inf = running mean of the T's measured while at inf (contention), re-weighted with the CURRENT w.
      - a probe may start only if B >= 0; a running probe is aborted (counted as downhill) the moment B < 0, so a probe's length
        shrinks automatically with its loss;
      - while at a capped setting, B < 0 sends the controller back to inf (catches false uphill acceptances).
      => cumulative J >= cumulative contention J - eps * cumulative contention J - (one window of loss + T_inf estimation error).
    A weight change resets step, backoff and the first direction (beta-linear model). At inf the model gates probing: none while
    w_v * beta_d < w_l / 2."""
    rng = random.Random(seed); n = len(T.ladder); out = []
    if ctrl == "fixed":
        return [J(w, T.at(fixed)) for w in wt]
    i = 0; cand = None; dirn = -1; step = 1; acc_cur = []; acc_c = []; lastw = None; fails = 0; backoff = 1; wait = 0
    m = margin if margin is not None else 3 * sig / math.sqrt(P)
    sv = sl = 0.0; ni = 0; B = 0.0; aborts = 0; resets = 0; NI0 = 2 * P      # T_inf from >= 2P windows before any probe
    for k, w in enumerate(wt):
        if w != lastw:
            dirn = +1 if w[0] * beta_d > w[1] else -1; acc_cur = []; cand = None; lastw = w; fails = 0; backoff = 1; wait = 0; step = 1
        cur = cand if cand is not None else i
        tv, tl = T.at(cur)
        out.append(J(w, (tv, tl)))
        mv, ml = tv + rng.gauss(0, sig), tl + rng.gauss(0, sig)
        meas = J(w, (mv, ml))
        if cur == 0: sv += mv; sl += ml; ni += 1
        if eps is not None and ni >= NI0:
            jinf = J(w, (sv / ni, sl / ni)); B += meas - jinf + eps * jinf
        if cand is None:
            acc_cur.append(meas)
            if eps is not None and i != 0 and ni >= NI0 and B < 0:          # budget exhausted at a capped setting: back to contention
                i = 0; acc_cur = []; step = 1; dirn = -1; wait = backoff; backoff = min(2 * backoff, bmax); resets += 1; continue
            if len(acc_cur) >= P:
                acc_cur = acc_cur[-P:]
                if wait > 0: wait -= 1; continue
                if i == 0 and w[0] * beta_d < w[1] / 2: continue
                if eps is not None and (ni < NI0 or B < 0): continue
                nxt = max(0, min(n - 1, i + dirn * step))
                if nxt == i: dirn = -dirn; step = 1; nxt = max(0, min(n - 1, i + dirn))
                if nxt == i: continue
                cand = nxt; acc_c = []
        else:
            acc_c.append(meas)
            abort = eps is not None and B < 0
            if abort or len(acc_c) >= P:
                d = st.mean(acc_c) - st.mean(acc_cur) if acc_cur else -1
                if abort: aborts += 1; d = -9
                if d > m:
                    dirn = 1 if cand > i else -1; i = cand; acc_cur = acc_c[:]; fails = 0; backoff = 1
                elif d >= -m and abs(cand - i) < n - 1 and 0 < cand < n - 1:
                    step = 2 * abs(cand - i)
                else:
                    dirn = -1 if cand > i else 1; step = 1; fails += 1
                    if fails >= 2 or i == 0 or i == n - 1:
                        wait = backoff; backoff = min(2 * backoff, bmax); fails = 0
                cand = None
    if stats is not None: stats.update(aborts=aborts, resets=resets)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("dirs", nargs="+"); ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--sig", type=float, default=0.02); ap.add_argument("--nw", type=int, default=400)
    ap.add_argument("--eps", type=float, default=None, help="v4.1 conservative budget allowance (fraction of contention J); omit = v4")
    a = ap.parse_args()
    TB = {}
    for d in a.dirs:
        tag = d.rstrip("/").split("/")[-1]
        for (v, fam), pts in tables(d).items(): TB[(f"{v} [{tag}]", fam)] = pts
    print(f"# BWA v4 ES replay: {a.nw} windows, seeds {a.seeds}, sigma_T/window {a.sig}; one-sided (pressurer cap only); "
          f"cells = pairs x {{eq, Dhi, Phi, sw50, sw200}}")
    print("# vs cont = J sum vs staying at contention (inf); vs oracle = vs best fixed setting (ex post); median over seeds [min]")
    lose = []; agg = []
    for (v, fam), pts in sorted(TB.items()):
        if len(pts) < 3: continue
        T = Truth(pts, fam)
        lad = ", ".join(("inf" if c == math.inf else (f"{c:.0f}" if fam == "stream" else f"{c:.2f}")) + f" J={pts[c][0] + pts[c][1]:.3f}" for c in T.ladder)
        print(f"\n== {v} | {fam}: {lad}")
        for tk in ("eq", "Dhi", "Phi", "sw50", "sw200"):
            wt = traj(tk, a.nw)
            Jc = sum(run(T, wt, "fixed", 0, fixed=0))
            orc = max(range(len(T.ladder)), key=lambda j: sum(run(T, wt, "fixed", 0, fixed=j)))
            Jo = sum(run(T, wt, "fixed", 0, fixed=orc))
            rs = [sum(run(T, wt, "es", s, sig=a.sig, eps=a.eps)) for s in range(a.seeds)]
            g = [x / Jc - 1 for x in rs]; go = [x / Jo - 1 for x in rs]
            lab = "inf" if T.ladder[orc] == math.inf else str(T.ladder[orc])
            print(f"   {tk:5s} v4 vs cont {st.median(g) * 100:+6.2f}% (min {min(g) * 100:+6.2f}%)  vs oracle {st.median(go) * 100:+6.2f}%  "
                  f"(oracle {lab}: {(Jo / Jc - 1) * 100:+.2f}% vs cont)")
            agg.append((v, fam, tk, st.median(g), min(g), st.median(go)))
            if min(g) < -0.005: lose.append((v, fam, tk, min(g)))
    print(f"\n== cells: {len(agg)}; below contention by > 0.5% in some seed: {len(lose)}")
    for x in lose: print(f"   {x[0]}|{x[1]} {x[2]}: {x[3] * 100:+.2f}%")
    print(f"== median gap to oracle over cells: {st.median([x[5] for x in agg]) * 100:+.2f}%  worst {min(x[5] for x in agg) * 100:+.2f}%")


if __name__ == "__main__":
    main()
