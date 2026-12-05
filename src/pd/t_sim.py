"""0-SU timeline replay of T (tail balance, 12-05 night): M2b's evidence generalized from "misses at the SLO" to "the requests at
risk at the scoring quantile q". Per block of N_q = (floor(k^2)+1)/(1-q) finished requests, take the floor(k^2)+1 requests with the
largest max(TTFT/SLO_TTFT, TPOT/SLO_TPOT) (the block's (1-q) tail); each votes for the side that binds it (TTFT ratio larger ->
toward Y, TPOT larger -> toward limit-prefill); same sign test (k = 2): with 5 votes, move only if all 5 agree. q = 0.9 (the
@90% goodput target) -> N = 50; q = 0.99 -> N = 500 and the tail are (nearly) the misses = M2b. Stationary point: the binding side
of the q-tail is balanced = equal tail slack at the target quantile. Dwell / mixing / no-guard as m2_sim.py.
usage: T_Q=0.9 python3 t_sim.py <job> <a|c> <origin glob> <Y1 glob> [seed]"""
import json, sys, glob, math, random, os
K = 2.0; NV = math.floor(K * K) + 1; Q = float(os.environ.get('T_Q', '0.9')); N = round(NV / (1 - Q))
job, sc, og, yg = sys.argv[1:5]; seed = int(sys.argv[5]) if len(sys.argv) > 5 else 0
T2 = os.environ.get('T_MODE') in ('T2', 'T3'); T3 = os.environ.get('T_MODE') == 'T3'
rng = random.Random(seed); DBG = os.environ.get('M2_DBG') == '1'
SV = {'a': 27.1, 'c': 28.2}[sc]; SL = {'a': 281.0, 'c': 1090.0}[sc]
RATES = {'a': ['1', '2.5', '5', '8', '11', '12', '13', '14', '15', '16'], 'c': ['0.5', '1', '1.75', '3', '3.5', '4', '4.5', '5']}[sc]
def load(g, r):
    j = json.load(open(glob.glob(f"{g}.r{r}.json")[0]))
    return [(t * 1e3, sum(l) * 1e3 / len(l)) if (t and l) else None for t, l in zip(j['ttfts'], j['itls'])]
LAD = ['Y1', 'Y2', 'Y4', 'pmoe', 'pm85']
i = 3; win = []; hold = 0; pmhits = 0; moves = 0
for r in RATES:
    O, Y = load(og, r), load(yg, r); dwellat = {k: 0 for k in LAD}; ok = tot = 0; nq = min(len(O), len(Y))
    for q in range(nq):
        rung = LAD[i]; p = {'pmoe': 0.0, 'Y4': 1 / 3, 'Y2': 2 / 3, 'Y1': 1.0, 'pm85': 0.0}[rung]
        x = Y[q] if rng.random() < p else O[q]; dwellat[rung] += 1
        if x is None: continue
        t, v = x; tot += 1; ok += (t <= SL and v <= SV)
        if hold > 0: hold -= 1; continue
        win.append(x)
        if len(win) < N: continue
        if T2:   # T2: evidence = all misses (M2b's a / b / c), padded with the nearest near-misses up to the decisive count NV
            ms = [z for z in win if z[0] > SL or z[1] > SV]
            if T3 and not ms:   # T3: a block without any miss meets the target -> no evidence, stay
                win = []; continue
            ev = ms + (sorted([z for z in win if z[0] <= SL and z[1] <= SV], key=lambda z: max(z[0] / SL, z[1] / SV))[-(NV - len(ms)):] if len(ms) < NV else [])
            a = sum(1 for t_, v_ in ev if (t_ > SL and v_ <= SV) or (t_ <= SL and v_ <= SV and t_ / SL > v_ / SV))
            c = sum(1 for t_, v_ in ev if t_ > SL and v_ > SV); b = len(ev) - a - c
        else:
            tail = sorted(win, key=lambda z: max(z[0] / SL, z[1] / SV))[-NV:]
            a = sum(1 for t_, v_ in tail if t_ / SL > v_ / SV); b = NV - a; c = 0
        n = a + b + c
        if a - (b + c) > K * math.sqrt(n) and i > 0:
            i -= 1; why = 'ttft'
        elif b - (a + c) > K * math.sqrt(n) and i < len(LAD) - 1:
            i += 1; pmhits += LAD[i] == 'pm85'; why = 'tpot'
        else:
            win = []; continue
        moves += 1
        if DBG: print(f"  DBG r{r} q {q}/{nq} {why} -> {LAD[i]}")
        mt = sum(z[0] for z in win) / len(win)
        hold = int((math.ceil(mt / 50) + 16) * 0.05 * float(r)); win = []
    tq = sum(dwellat.values())
    print(f"r{r}: attainment {ok / max(tot, 1):.3f}  dwell " + " ".join(f"{k}:{100 * v / tq:.0f}" for k, v in dwellat.items() if v))
print(f"q {Q} N {N}; moves {moves}; steps into the limit-prefill side: {pmhits}")
