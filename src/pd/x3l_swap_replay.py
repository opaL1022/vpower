"""0-SU replay of X3L toward-Y decisions with swapped inputs (12-05, after 973185).
For each logged toward-Y decision (xd, d=+1) at a rate, recompute dpass_q's corners (LCB with dT - kSE, UCB with dT + kSE) with
  P_log : (not available -- the logged lcb/ucb are shown instead)
  A     : the population of this rate (this arm's own requests from the rate json; it sat at origin) and the logged (lagged) rho
  B     : same population and the rate's mean window rho (x.rho)
  C     : same population and rho_eff = W/(1+W), W = the population's mean queueing wait / s_l
and print the population's measured queueing wait/s (median over requests with t > s_l) next to rho/(1-rho) of B.
usage: python3 x3l_swap_replay.py <bwa.jsonl> <pk.out> <rate json prefix> <Sv ms> <Sl ms> <rate> [<rate> ...]"""
import json, sys, statistics as st
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from bwa_ctrl8 import dpass_q
f, pk, pre, Sv, Sl = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), float(sys.argv[5]); rates = sys.argv[6:]
W = [json.loads(x) for x in open(f)]
ends = []
for l in open(pk, errors='ignore'):
    if 'rc=0' in l:
        p = l.split(); nm = p[0][p[0].rfind('.r') + 1:]
        h, m, s = map(int, p[2].split(':')); ends.append((nm, h * 3600 + m * 60 + s))
off = ends[-1][1] + 3 - W[-1]['t']; prev = ends[0][1]; seg = {}
for nm, e in ends:
    seg[nm] = [w for w in W if prev <= w['t'] + off < e and w.get('x')]; prev = e
s_l = Sl / 7.5
for r in rates:
    sel = seg.get('r' + r) or []
    j = json.load(open(f"{pre}.r{r}.json"))
    P = [(t * 1e3, sum(l) * 1e3 / len(l)) for t, l in zip(j['ttfts'], j['itls']) if t and l]
    rho_now = st.mean(w['x']['rho'] for w in sel)
    ws = [(t - s_l) / s_l for t, _ in P if t > s_l]
    Wm = st.mean(ws) * len(ws) / len(P) if ws else 0.0   # mean wait/s over the whole population (0 for unqueued)
    rho_eff = Wm / (1 + Wm)   # C: the rho whose rho/(1-rho) equals the measured mean wait/s (M/M/1 inversion)
    miss = sum(1 for t, v in P if not (t <= Sl and v <= Sv))
    print(f"r{r}: npop {len(P)} misses {miss}; rho now {rho_now:.2f} -> rho/(1-rho) {rho_now/(1-rho_now):.2f}; measured wait/s median {st.median(ws) if ws else 0:.2f}, mean(all) {Wm:.2f} -> rho_eff {rho_eff:.2f}")
    D = [d for w in sel for d in (w.get('xd') or []) if d['d'] > 0 and 'dl' in d]
    for d in D:
        k = d['k']; out = []
        for lab, rho in (('A', d['rho']), ('B', rho_now), ('C', rho_eff)):
            lo = dpass_q(P, Sv, Sl, s_l, d['Tv'], d['Tl'], rho, d['dv'] - k * d['sv'], d['dl'] - k * d['sl'])
            hi = dpass_q(P, Sv, Sl, s_l, d['Tv'], d['Tl'], rho, d['dv'] + k * d['sv'], d['dl'] + k * d['sl'])
            mid = dpass_q(P, Sv, Sl, s_l, d['Tv'], d['Tl'], rho, d['dv'], d['dl'])
            out.append(f"{lab} lcb {lo:4d} mid {mid:4d} ucb {hi:4d}")
        print(f"   n {d['n']:3d} logged {d['r']:6s}/{d['why']:6s} lcb {d['lcb']:4d} ucb {d['ucb']:4d} | dl {d['dl']:+.3f}+-{d['sl']:.3f} dv/Tv {d['dv']/d['Tv']:+.3f} | " + " | ".join(out))
