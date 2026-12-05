"""0-SU replay of toward-Y decisions with a population of the size a rule would really have (12-05, after X4 973423).
rule 'reset': requests finished at the committed origin since the last load-detector reset (count = sum of nttft over windows
since x.r last changed with x.i == origin); 'probe': since the probe started (pos windows back). The population is a random
subsample of that size from this rate's own requests (rate json), seeds 0..9; reports how many seeds give LCB > 0.
usage: python3 popsize_replay.py <bwa.jsonl> <pk.out> <rate json prefix> <Sv> <Sl> <rule> <rate> [...]"""
import json, sys, random, statistics as st
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from bwa_ctrl8 import dpass_q
f, pk, pre, Sv, Sl, rule = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), float(sys.argv[5]), sys.argv[6]
W = [json.loads(x) for x in open(f)]
ends = []
for l in open(pk, errors='ignore'):
    if 'rc=0' in l:
        p = l.split(); nm = p[0][p[0].rfind('.r') + 1:]
        h, m, s = map(int, p[2].split(':')); ends.append((nm, h * 3600 + m * 60 + s))
off = ends[-1][1] + 3 - W[-1]['t']
idx = {}; prev = ends[0][1]
for nm, e in ends:
    idx[nm] = [i for i, w in enumerate(W) if prev <= w['t'] + off < e and w.get('x')]; prev = e
s_l = Sl / 7.5
for r in sys.argv[7:]:
    I = idx.get('r' + r) or []
    j = json.load(open(f"{pre}.r{r}.json"))
    P = [(t * 1e3, sum(l) * 1e3 / len(l)) for t, l in zip(j['ttfts'], j['itls']) if t and l]
    rho_now = st.mean(W[i]['x']['rho'] for i in I)
    out = []
    for i in I:
        for d in (W[i].get('xd') or []):
            if d['d'] <= 0 or 'dl' not in d: continue
            if rule == 'reset':
                k0 = i
                while k0 > 0 and W[k0 - 1].get('x') and W[k0 - 1]['x']['r'] == W[i]['x']['r']: k0 -= 1
            else:
                k0 = max(0, i - d['pos'])
            npop = sum(W[k].get('nttft', 0) for k in range(k0, i + 1) if W[k].get('x') and W[k]['x']['i'] == 5 and W[k]['rung'] == 'pmoe')
            npop = min(npop, len(P)); acc = 0
            for seed in range(10):
                Q = random.Random(seed).sample(P, npop) if npop else []
                if Q and dpass_q(Q, Sv, Sl, s_l, d['Tv'], d['Tl'], rho_now, d['dv'] - d['k'] * d['sv'], d['dl'] - d['k'] * d['sl']) > 0:
                    acc += 1
            und = 0   # X5 rule 2: logged reject with UCB<=0, population without a miss and < 378 requests -> undecided
            if d['r'] == 'reject' and d.get('ucb', 1) <= 0:
                Q = random.Random(0).sample(P, npop) if npop else []
                und = int(sum(1 for t, v in Q if not (t <= Sl and v <= Sv)) == 0 and npop < 378)
            out.append((d['n'], npop, acc, und))
    big = [o for o in out if o[2] >= 5]
    print(f"r{r} rule {rule}: toY decisions {len(out)}, median npop {st.median([o[1] for o in out]) if out else 0}, accept(>=5/10 seeds) {len(big)} {[o[:3] for o in big[:4]]}, reject->undecided {sum(o[3] for o in out)}")
