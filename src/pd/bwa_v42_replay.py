"""bwa_v42_replay.py -- replay check of the v4.2 controller options (bwa_ctrl.ES41: bmode / jump / cool) before G2 rerun.
usage: python bwa_v42_replay.py [--variants v41,v42a,...]

(a) synthetic: the 45-cell replay of bwa_es_replay.py (yk11_970667 + yk12_970823 tables, iid noise sigma 0.02, 10 seeds,
    400 and 2000 windows) -- criterion: 0 cells more than 0.5 % below contention; retention = gain / oracle gain (oracle > 1 %).
(b) trace-driven on G2 970963: each full-length contention run (g2cont, 2 per pair and rep, ~198 windows of 10 ms) is the
    noise + drift trace; rung r at window k reads cont[k] + (fixed-arm mean at r - fixed-arm mean at inf) of the same pair and
    rep. Weights as on the GPU: eq, Dhi, Phi, sw200 (20 windows per half period), fb (w_v = EMA of latency / SLO, latency =
    alone chunk / T_v, SLO = 2 x alone, w_l = 1, wtol 0.25). Not modelled: the ~1-window lag after a rung change.
    Reports per variant: probes in the moe|pmoe cells, worst gain vs contention, cells below -0.5 %, retention.
"""
import argparse, json, math, random, statistics as st, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bwa_es_replay as E
from bwa_ctrl import ES41

R0 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../results/yld")
VAR = {
    "v41":  dict(bmode="all"),
    "v42a": dict(bmode="capped"),
    "v42b": dict(bmode="capped", cool=True),
    "v42c": dict(bmode="capped", jump=3.0),
    "v42d": dict(bmode="capped", jump=3.0, cool=True),
    "v42e": dict(bmode="capped", jump=3.0, cool=True, lag=True, lossmem=True),
    "v42f": dict(bmode="capped", jump=3.0, lag=True, lossmem=True),
}


def drive(ctrl, ws, meas_fn, truth_fn):
    out = []
    for k, w in enumerate(ws):
        r = ctrl.setting(w); tv, tl = meas_fn(k, r)
        out.append(truth_fn(k, r, w)); ctrl.observe(w, tv, tl)
    return out


def synthetic(var, nw, seeds=10, sig=0.02, eps=0.001):
    TB = {}
    for d in ("yk11_970667", "yk12_970823"):
        for (v, fam), pts in E.tables(f"{R0}/{d}").items(): TB[(f"{v} [{d}]", fam)] = pts
    worst = []; rets = []; bad = 0; moe = []
    for (v, fam), pts in sorted(TB.items()):
        if len(pts) < 3: continue
        T = E.Truth(pts, fam); n = len(T.ladder)
        for tk in ("eq", "Dhi", "Phi", "sw50", "sw200"):
            wt = E.traj(tk, nw)
            Jr = [sum(E.J(w, T.at(j)) for w in wt) for j in range(n)]; Jc = Jr[0]; og = max(Jr) / Jc - 1
            g = []
            for s in range(seeds):
                rng = random.Random(s); c = ES41(n, sig=sig, eps=eps, **VAR[var])
                o = drive(c, wt, lambda k, r: (T.at(r)[0] + rng.gauss(0, sig), T.at(r)[1] + rng.gauss(0, sig)),
                          lambda k, r, w: E.J(w, T.at(r)))
                g.append(sum(o) / Jc - 1)
                if "moe" in v and fam == "pmoe": moe.append(c.probes)
            worst.append((min(g), v, fam, tk)); bad += min(g) < -0.005
            if og > 0.01: rets.append(st.median(g) / og)
    w = min(worst)
    return dict(cells=len(worst), bad=bad, worst=f"{w[0] * 100:+.2f}% {w[1]}|{w[2]} {w[3]}", ret=st.median(rets), nret=len(rets),
                moe_probes=st.median(moe) if moe else None)


def traces(d=f"{R0}/yk13_970963"):
    R = [json.loads(l) for l in open(f"{d}/ybw.jsonl")]
    cal = next(r for r in R if r.get("kind") == "g2cal"); VAL = cal["victims"]
    fix = {}; cont = {}
    for r in R:
        if r.get("kind") == "g2fix":
            g = [a for a in r["recs"][2:] if a[4] is not None and a[5] is not None]
            fix.setdefault((r["rep"], r["victim"], r["fam"]), {})[r["rung"]] = (st.mean(a[4] for a in g), st.mean(a[5] for a in g))
        if r.get("kind") == "g2cont":
            cont.setdefault((r["rep"], r["victim"], r["fam"]), []).append([(a[4], a[5]) for a in r["recs"] if a[4] is not None and a[5] is not None])
    return fix, cont, VAL


def wseq(kind, tr, va):
    n = len(tr)
    if kind == "eq": return [(1.0, 1.0)] * n
    if kind == "Dhi": return [(1.0, 0.2)] * n
    if kind == "Phi": return [(0.2, 1.0)] * n
    if kind == "sw200": return [((1.0, 0.2) if (k // 20) % 2 == 0 else (0.2, 1.0)) for k in range(n)]
    return None


def tracedriven(var, gpu_like=False, lagf=0.3, eps=0.001):
    """gpu_like: the window after a rung change reads lagf x old rung + (1 - lagf) x new (chunks in flight), and the fb weight
    starts as on the GPU harness of 970963 (lat_ema = alone / 0.35, i.e. w_v 1.43 decaying)."""
    fix, cont, VAL = traces(); res = []; moe = []
    for key, trs in sorted(cont.items()):
        rep, v, fam = key; F = fix[key]; n = len(F); va = VAL[v]
        dl = {r: (F[r][0] - F[0][0], F[r][1] - F[0][1]) for r in F}
        for ti, tr in enumerate(trs):
            sig = max(0.01, st.pstdev([a + b for a, b in tr]) / math.sqrt(2))
            for wk in ("eq", "Dhi", "Phi", "sw200", "fb"):
                c = ES41(n, sig=sig, eps=eps, wtol=(0.25 if wk == "fb" else 0.0), **VAR[var])
                ws = wseq(wk, tr, va); outc = []; outj = []; lat = (va / 0.35) if gpu_like else None; fbw = None; pr = 0
                mean_tv0 = st.mean(a for a, _ in tr)
                for k, x in enumerate(tr):
                    if wk == "fb":
                        w = (lat / (2 * va), 1.0) if lat is not None else (1 / (2 * mean_tv0), 1.0)
                    else:
                        w = ws[k]
                    r = c.setting(w)
                    if gpu_like and r != pr:
                        tv = x[0] + (1 - lagf) * dl[r][0] + lagf * dl[pr][0]; tl = x[1] + (1 - lagf) * dl[r][1] + lagf * dl[pr][1]
                    else:
                        tv, tl = x[0] + dl[r][0], x[1] + dl[r][1]
                    pr = r
                    c.observe(w, tv, tl)
                    lv = va / tv; lat = lv if lat is None else 0.7 * lat + 0.3 * lv
                    wy = (1 / (2 * mean_tv0), 1.0) if wk == "fb" else w          # common yardstick for fb, as in yld_g2_an
                    outj.append(wy[0] * tv + wy[1] * tl); outc.append(wy[0] * x[0] + wy[1] * x[1])
                    if wk != "fb": pass
                Jc = sum(outc); gain = sum(outj) / Jc - 1
                if wk == "fb": W = [(1 / (2 * mean_tv0), 1.0)] * len(tr)
                else: W = ws
                Jr = {r: sum(w[0] * (x[0] + dl[r][0]) + w[1] * (x[1] + dl[r][1]) for w, x in zip(W, tr)) for r in F}
                og = max(Jr.values()) / Jr[0] - 1
                res.append((gain, og, rep, v, fam, wk, ti, c.probes, c.aborts))
                if v == "moe_128" and fam == "pmoe": moe.append((wk, c.probes, round(gain * 100, 2), round(og * 100, 2)))
    bad = [x for x in res if x[0] < -0.005]; worst = min(res)
    rets = [x[0] / x[1] for x in res if x[1] > 0.01]
    return dict(n=len(res), bad=len(bad), worst=f"{worst[0] * 100:+.2f}% {worst[3]}|{worst[4]} {worst[5]} rep{worst[2]}",
                ret=st.median(rets), nret=len(rets), res=res, moe=moe)


def nfcheck(var, gpu_like=True, eps=0.001, an=f"{R0}/yk13_970963/ybw_an.txt"):
    """predicted gain (mean of the two contention traces) vs the 970963 noise floor of the same cell (v41 rows of ybw_an.txt)."""
    import re
    NF = {}
    for l in open(an):
        m = re.match(r"\s+rep (\d) (\S+)\s*\|(\S+)\s+v41\s+(\S+)\s+gain\s+(\S+)% \[nf (\S+)%\]", l)
        if m: NF[(int(m[1]), m[2], m[3], m[4])] = (float(m[5]), float(m[6]))
    t = tracedriven(var, gpu_like=gpu_like, eps=eps); G = {}
    for x in t["res"]: G.setdefault((x[2], x[3], x[4], x[5]), []).append(x[0] * 100)
    rows = []
    for k, gs in sorted(G.items()):
        if k in NF: rows.append((st.mean(gs), NF[k][1], NF[k][0], k))
    fails = [r for r in rows if r[0] < -r[1]]
    return rows, fails, t


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--variants", default=",".join(VAR)); ap.add_argument("--detail", default="")
    a = ap.parse_args()
    for var in a.variants.split(","):
        print(f"== {var} {VAR[var]}")
        for nw in (400, 2000):
            s = synthetic(var, nw)
            print(f"   synthetic {nw:4d} windows: cells {s['cells']}, below -0.5%: {s['bad']}, worst {s['worst']}, "
                  f"retention median {s['ret']:.2f} (n {s['nret']}), moe|pmoe probes median {s['moe_probes']}")
        t = tracedriven(var)
        print(f"   trace-driven 970963: runs {t['n']}, below -0.5%: {t['bad']}, worst {t['worst']}, retention median {t['ret']:.2f} (n {t['nret']})")
        mp = {}
        for wk, p, g, og in t["moe"]: mp.setdefault(wk, []).append((p, g, og))
        print("   moe|pmoe (probes, gain%, oracle%): " + "; ".join(f"{wk} " + " ".join(f"({p},{g:+.1f},{og:+.1f})" for p, g, og in xs) for wk, xs in mp.items()))
        if var in a.detail.split(","):
            for x in sorted(t["res"], key=lambda x: (x[3], x[4], x[5])):
                print(f"      {x[3]}|{x[4]} {x[5]:5s} rep{x[2]} tr{x[6]} gain {x[0] * 100:+6.2f}% oracle {x[1] * 100:+6.2f}% probes {x[7]} aborts {x[8]}")


if __name__ == "__main__":
    main()
