"""0-SU timeline replay of M2c (coordinator 12-05 night): M2b with the sign test's independent unit changed from the request to
the concurrency cluster. Misses whose relevant intervals overlap in time share the cause (the same decode batches for a TPOT
miss, the same prefill queue for a TTFT miss), so they are one piece of evidence: per miss type, overlapping intervals are
merged and the clusters are counted (a', b', c'); the test is unchanged: a' - (b' + c') > k sqrt(n'). No new constant.
  TTFT-miss interval = [arrival, arrival + TTFT]; TPOT-miss interval = [arrival + TTFT, arrival + TTFT + decode time];
  both-miss = the union [arrival, end]. Arrival = segment start + q / rate [approximation: the bench's Poisson arrival times
  are not in the result json; the error is ~sqrt(q)/rate, well below a decode lifetime of ~5 s].
Block modes: M2C_BLOCK=full -> N = 500 requests as M2b; =miss -> closes at floor(k^2)+1 = 5 clusters (or N requests).
Same mixing assumption as m2_sim.py (Y4 / Y2 = Y1 request with p 1/3 / 2/3), no guard, pm85 counted only.
usage: M2C_BLOCK=full|miss python3 m2c_sim.py <job> <a|c> <origin glob> <Y1 glob> [seed]"""
import json, sys, glob, math, random, os
K = 2.0; N = round((math.floor(K * K) + 1) / (1 - 0.99)); NMIN = math.floor(K * K) + 1
job, sc, og, yg = sys.argv[1:5]; seed = int(sys.argv[5]) if len(sys.argv) > 5 else 0
rng = random.Random(seed); BLOCK = os.environ.get('M2C_BLOCK', 'miss'); DBG = os.environ.get('M2_DBG') == '1'
UNIT = os.environ.get('M2C_UNIT', 'cluster')   # 'request' reproduces m2_sim (check)
SV = {'a': 27.1, 'c': 28.2}[sc]; SL = {'a': 281.0, 'c': 1090.0}[sc]
RATES = {'a': ['1', '2.5', '5', '8', '11', '12', '13', '14', '15', '16'], 'c': ['0.5', '1', '1.75', '3', '3.5', '4', '4.5', '5']}[sc]
def load(g, r):
    j = json.load(open(glob.glob(f"{g}.r{r}.json")[0]))
    return [(t * 1e3, sum(l) * 1e3 / len(l), sum(l) * 1e3) if (t and l) else None for t, l in zip(j['ttfts'], j['itls'])]
def kind(t, v):
    return 'a' if (t > SL and v <= SV) else 'b' if (t <= SL and v > SV) else 'c' if (t > SL and v > SV) else None
def counts(win):
    iv = {'a': [], 'b': [], 'c': []}
    for arr, (t, v, d) in win:
        k = kind(t, v)
        if k == 'a': iv[k].append((arr, arr + t))
        elif k == 'b': iv[k].append((arr + t, arr + t + d))
        elif k == 'c': iv[k].append((arr, arr + t + d))
    if UNIT == 'request':
        return {k: len(v) for k, v in iv.items()}
    out = {}
    for k, L in iv.items():
        L.sort(); m = 0; end = -1e18
        for s, e in L:
            if s > end: m += 1; end = e
            else: end = max(end, e)
        out[k] = m
    return out
LAD = ['Y1', 'Y2', 'Y4', 'pmoe', 'pm85']
i = 3; win = []; hold = 0; pmhits = 0; t0 = 0.0
for r in RATES:
    O, Y = load(og, r), load(yg, r); dwellat = {k: 0 for k in LAD}; ok = tot = 0; nq = min(len(O), len(Y))
    for q in range(nq):
        rung = LAD[i]; p = {'pmoe': 0.0, 'Y4': 1 / 3, 'Y2': 2 / 3, 'Y1': 1.0, 'pm85': 0.0}[rung]
        x = Y[q] if rng.random() < p else O[q]; dwellat[rung] += 1
        if x is None: continue
        t, v, d = x; tot += 1; ok += (t <= SL and v <= SV)
        if hold > 0: hold -= 1; continue
        win.append((t0 + 1e3 * q / float(r), x))
        cn = counts(win); n = sum(cn.values())
        if BLOCK == 'miss':
            if n < NMIN and len(win) < N: continue
        elif len(win) < N: continue
        a, b, c = cn['a'], cn['b'], cn['c']
        if n and a - (b + c) > K * math.sqrt(n) and i > 0:
            i -= 1; why = 'ttft'
        elif n and b - (a + c) > K * math.sqrt(n) and i < len(LAD) - 1:
            i += 1; pmhits += LAD[i] == 'pm85'; why = 'tpot'
        else:
            win = []; continue
        if DBG: print(f"  DBG r{r} q {q}/{nq} {why} -> {LAD[i]} clusters {a} {b} {c} blk {len(win)}")
        mt = sum(x_[1][0] for x_ in win) / len(win)
        hold = int((math.ceil(mt / 50) + 16) * 0.05 * float(r)); win = []
    t0 += 1e3 * nq / float(r)
    tq = sum(dwellat.values())
    print(f"r{r}: attainment {ok / max(tot, 1):.3f}  dwell " + " ".join(f"{k}:{100 * v / tq:.0f}" for k, v in dwellat.items() if v))
print(f"N {N} block {BLOCK} unit {UNIT}; steps into the limit-prefill side: {pmhits}")
