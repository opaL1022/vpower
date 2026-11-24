"""a0_sloscale.py -- DistServe-style SLO-scale sweep over the existing A0 per-request data (0 SU).

For each arm: TTFT and TPOT thresholds are both multiplied by s (s = 0.25, 0.4, 0.5, 0.75, 1.0; s = 1 is the
SCOREBOARD tight setting 7.5 x solo of the strongest baseline). goodput(s) = largest rate where >= 90% of the kept
requests meet both, linear interpolation between grid points (same rule as score.py); '<R' = fails already at the
lowest grid point (no extrapolation), '>=R' = meets it at every grid point.
Sarathi-style capacity: largest rate with P99 over all inter-token gaps <= m x T_iter (m = 2, 3, 5) and median
(TTFT - TTFT_solo) < 2 s (pass/fail per grid point, reported as the last passing grid rate, no interpolation), T_iter = median solo ITL of the same strongest baseline.
Rep 1 and rep 2 are both scored; the table shows rep1 / rep2.
usage: python3 a0_sloscale.py results/a0 <prefix[+prefix]> [cand]   e.g. a0t+a0tm, a0, a8
"""
import os, sys, glob, json, pickle, statistics, re
sys.path.insert(0, os.path.dirname(__file__))
import score as S
import a0_report as R

SC = (0.25, 0.4, 0.5, 0.75, 1.0)
MS = (2, 3, 5)
CACHE = {}


def pts_of(d, arm):
    key = (d, arm)
    if key in CACHE:
        return CACHE[key]
    cf = os.path.join(d, f".{arm}.sloscale.pkl")
    if os.path.exists(cf):
        CACHE[key] = pickle.load(open(cf, "rb")); return CACHE[key]
    out = []
    for f in glob.glob(os.path.join(d, f"{arm}.r*.json")):
        m = re.search(r"\.r([\d.]+)\.json$", f)
        if not m:
            continue
        dd, keep = S.load(f)
        tt = [dd["ttfts"][i] for i in keep]
        tp = [sum(dd["itls"][i]) / len(dd["itls"][i]) for i in keep]
        gaps = sorted(g for i in keep for g in dd["itls"][i])
        p99 = gaps[min(len(gaps) - 1, int(len(gaps) * .99))] if gaps else float("nan")
        out.append(dict(rate=float(m.group(1)), tt=tt, tp=tp, tbt99=p99))
    out.sort(key=lambda p: p["rate"])
    pickle.dump(out, open(cf, "wb"))
    CACHE[key] = out
    return out


def cross(pts, val, th):
    """largest rate with val >= th (val decreasing in rate), linear interpolation; no extrapolation."""
    if not pts:
        return "n/a"
    if val(pts[0]) < th:
        return f"<{pts[0]['rate']:g}"
    for a, b in zip(pts, pts[1:]):
        va, vb = val(a), val(b)
        if va >= th and vb < th:
            return f"{a['rate'] + (b['rate'] - a['rate']) * (va - th) / (va - vb):.2f}"
    return f">={pts[-1]['rate']:g}"


def last_ok(pts, ok):
    """pass/fail criterion: last grid rate that passes before the first failure (no interpolation)."""
    if not pts:
        return "n/a"
    if not ok(pts[0]):
        return f"<{pts[0]['rate']:g}"
    for a, b in zip(pts, pts[1:]):
        if not ok(b):
            return f"{a['rate']:g}"
    return f">={pts[-1]['rate']:g}"


def num(g):
    try:
        return float(g.lstrip("<>="))
    except Exception:
        return float("nan")


def main(root, pre, cand="chunk+mixed"):
    os.environ["A0_CAND"] = cand
    pres = pre.split("+")
    for wl in ("a", "b", "c"):
        reps = {r: R.arms_multi(root, pres, wl, r) for r in (1, 2)}
        if not reps[1]:
            continue
        # strongest baseline exactly as a0_report: rank candidates under the strictest (component-wise min) solo
        solos = {a: S.solo_vals(os.path.join(d, R.base_of(a) + ".solo.json")) for a, d in reps[1].items() if R.cand(a)}
        strict = {k: min(v[k] for v in solos.values()) for k in ("ttft", "tpot", "titer")}
        rank = {}
        for a in solos:
            rank[a] = statistics.mean(num(S.score_arm(reps[r][a], R.base_of(a), strict)["gp7.5_90"]) for r in (1, 2) if a in reps[r])
        best = max(rank, key=rank.get)
        solo = solos[best]
        print(f"\n#### workload ({wl}) -- thresholds from {best} solo: TTFT_solo {solo['ttft']*1e3:.1f} ms, TPOT_solo {solo['tpot']*1e3:.2f} ms, T_iter {solo['titer']*1e3:.2f} ms")
        print("goodput (req/s, 90% attain) at SLO scale s (TTFT <= s*7.5*TTFT_solo and TPOT <= s*7.5*TPOT_solo), rep1 / rep2;"
              " Sarathi capacity: P99 TBT <= m*T_iter and median queue < 2 s\n")
        hdr = " | ".join(f"s={s:g} ({s*7.5*solo['ttft']*1e3:.0f} ms / {s*7.5*solo['tpot']*1e3:.1f} ms)" for s in SC)
        print(f"| arm | {hdr} | " + " | ".join(f"TBT m={m} ({m*solo['titer']*1e3:.1f} ms)" for m in MS) + " |")
        print("|--|" + "--|" * (len(SC) + len(MS)))
        best_at = {s: [] for s in SC}; best_m = {m: [] for m in MS}
        rows = []
        order = sorted(reps[1], key=lambda a: (not a.startswith("chunk"), a.endswith("_noov"), int(re.sub(r"\D", "", R.base_of(a)) or 0), a))
        for arm in order:
            cells, vals = [], {}
            for s in SC:
                gs = []
                for r in (1, 2):
                    if arm not in reps[r]:
                        continue
                    P = pts_of(reps[r][arm], R.base_of(arm))
                    T1, T2 = s * 7.5 * solo["ttft"], s * 7.5 * solo["tpot"]
                    gs.append(cross(P, lambda p: sum(1 for a, b in zip(p["tt"], p["tp"]) if a <= T1 and b <= T2) / max(1, len(p["tt"])), 0.90))
                cells.append(" / ".join(gs)); vals[s] = statistics.mean(num(g) for g in gs)
            for m in MS:
                gs = []
                for r in (1, 2):
                    if arm not in reps[r]:
                        continue
                    P = pts_of(reps[r][arm], R.base_of(arm))
                    ok = lambda p: 1.0 if (p["tbt99"] <= m * solo["titer"] and statistics.median([t - solo["ttft"] for t in p["tt"]]) < 2.0) else 0.0
                    gs.append(last_ok(P, ok))
                cells.append(" / ".join(gs)); vals[f"m{m}"] = statistics.mean(num(g) for g in gs)
            rows.append((arm, vals))
            print(f"| {arm} | " + " | ".join(cells) + " |")
        print("\nwinner per column (mean of reps; '<' / '>=' values taken at the grid bound, so ties at a bound are not real wins):")
        for k in list(SC) + [f"m{m}" for m in MS]:
            col = sorted(((v[k], a) for a, v in rows if v[k] == v[k]), reverse=True)
            lab = f"s={k:g}" if not isinstance(k, str) else f"TBT {k}"
            print(f"- {lab}: " + ", ".join(f"{a} {x:.2f}" for x, a in col[:4]))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "chunk+mixed")
