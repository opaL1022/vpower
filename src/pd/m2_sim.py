"""0-SU timeline replay of M' (coordinator 12-05): M without the load detector / reset; evidence = the last N requests finished at
the committed point (cleared on a move); N = (floor(k^2) + 1) / (1 - 0.99) = 500 at k = 2 -- the sign test's smallest decisive
count (all of one type: n > k sqrt(n) -> n >= 5) at the v1 @99% miss rate. Guard not simulated.
Requests of each rate are taken in arrival order from the fixed arms of one job: committed at the origin -> the pd_prio_go
request with that index, at Y1 -> the fixed-Y1 request; at Y4 / Y2 (no fixed arm with this config) -> the Y1 request with
probability 1/3 / 2/3 else the origin's [assumption, marked]; a step to the limit-prefill side is only counted (no data).
Dwell after a move = (mean TTFT of the evidence / 50 ms + 16) windows, converted to requests at the arrival rate.
The rate ladder is run in order without a reset (state carries over), as on the GPU.
usage: python3 m2_sim.py <job> <scenario a|c> <origin arm dir glob> <Y1 arm dir glob> [seed]"""
import json, sys, glob, math, random
K = 2.0; N = round((math.floor(K * K) + 1) / (1 - 0.99))
job, sc, og, yg = sys.argv[1:5]; seed = int(sys.argv[5]) if len(sys.argv) > 5 else 0
rng = random.Random(seed)
import os
FULL = os.environ.get('M2_FULL') == '1'
MISS = os.environ.get('M2_MODE') == 'miss'   # variant E: block = until floor(k^2)+1 misses or N requests
NMIN = math.floor(K * K) + 1
DBG = os.environ.get('M2_DBG') == '1'
MULTI = os.environ.get('M2_MULTI') == '1'
EXACT = os.environ.get('M2_EXACT') == '1'   # exact one-sided binomial sign test at alpha = 1 - Phi(k) instead of the normal approximation
from statistics import NormalDist
ALPHA = 1 - NormalDist().cdf(K)
if EXACT:
    NMIN = next(n for n in range(1, 50) if 0.5 ** n < ALPHA)
def sig(x, n):
    if not EXACT: return x - (n - x) > K * math.sqrt(n)
    return sum(math.comb(n, j) for j in range(x, n + 1)) * 0.5 ** n < ALPHA   # decide only on a full window of N, then start a new one
SV = {'a': 27.1, 'c': 28.2}[sc]; SL = {'a': 281.0, 'c': 1090.0}[sc]
RATES = {'a': ['1', '2.5', '5', '8', '11', '12', '13', '14', '15', '16'], 'c': ['0.5', '1', '1.75', '3', '3.5', '4', '4.5', '5']}[sc]
def load(g, r):
    f = glob.glob(f"{g}.r{r}.json")[0]; j = json.load(open(f))
    return [(t * 1e3, sum(l) * 1e3 / len(l)) if (t and l) else None for t, l in zip(j['ttfts'], j['itls'])]
LAD = ['Y1', 'Y2', 'Y4', 'pmoe', 'pm85']
i = 3; win = []; hold = 0; pmhits = 0
for r in RATES:
    O, Y = load(og, r), load(yg, r); dwellat = {k: 0 for k in LAD}; ok = tot = 0
    for q in range(min(len(O), len(Y))):
        rung = LAD[i]
        p = {'pmoe': 0.0, 'Y4': 1 / 3, 'Y2': 2 / 3, 'Y1': 1.0, 'pm85': 0.0}[rung]
        x = Y[q] if rng.random() < p else O[q]
        dwellat[rung] += 1
        if x is None: continue
        t, v = x; tot += 1; ok += (t <= SL and v <= SV)
        if hold > 0: hold -= 1; continue
        win.append(x)
        if MISS:   # block closes at the sign test's smallest decisive miss count (or N requests): one look per block
            nm = sum(1 for t_, v_ in win if t_ > SL or v_ > SV)
            if nm < NMIN and len(win) < N: continue
        elif FULL and len(win) < N: continue
        win = win[-N:]
        a = sum(1 for t, v in win if t > SL and v <= SV); b = sum(1 for t, v in win if t <= SL and v > SV); c = sum(1 for t, v in win if t > SL and v > SV)
        n = a + b + c
        # variant MULTI: step count = floor(excess / (k sqrt n)) (the test's own scale; 1 at the threshold), capped by the ladder
        st = (lambda x: max(1, int((x - (n - x)) / (K * math.sqrt(n))))) if MULTI else (lambda x: 1)
        if n and sig(a, n) and i > 0:
            i = max(0, i - st(a))
        elif n and sig(b, n) and i < len(LAD) - 1:
            i = min(len(LAD) - 1, i + st(b)); pmhits += LAD[i] == 'pm85'
            if DBG and LAD[i] == 'pm85': print(f'  DBG r{r} q {q}/{min(len(O), len(Y))} step-> pm85 from {LAD[i-1]} abc {a} {b} {c} blk {len(win)}')
        else:
            if FULL or MISS: win = []   # one look per N requests: the window is the test's sample, then a fresh one
            continue
        mt = sum(t for t, _ in win) / len(win)
        hold = int((math.ceil(mt / 50) + 16) * 0.05 * float(r)); win = []
    tot_q = sum(dwellat.values())
    print(f"r{r}: attainment {ok / max(tot, 1):.3f}  dwell " + " ".join(f"{k}:{100 * v / tot_q:.0f}" for k, v in dwellat.items() if v))
print(f"N {N}; steps into the limit-prefill side: {pmhits}")
