"""0-SU replay of the minimal controller M (coordinator 12-05): at the committed point, from the requests finished since it last
changed, a = TTFT-only misses, b = TPOT-only misses, c = both. Toward yield (Y) if a - (b + c) > k sqrt(a + b + c) ("TTFT misses
are the majority and TPOT has margin" = misses involving TPOT are a minority, sign test at the controller's k); toward
limit-prefill if b - (a + c) > k sqrt(a + b + c); else stay. No probes. Guard and load reset -> origin as before.
Inputs: per-rate miss types of the fixed arms (origin = pd_prio_go, Y1 = fixed Y1) in rates.txt of the given jobs.
Output per scenario / rate: M's direction at the origin and at Y1 for every replicate, the predicted resting point, and the number
of requests M needs at the origin before its first move (k^2 (a+b+c)/(a-(b+c))^2 scaled to the observed miss rate) next to the
mean spacing of load-detector resets in X3L 973185 (requests between resets) -- M must decide before a reset sends it back.
usage: python3 m_replay.py"""
import re, math, json, collections
K = 2.0
JOBS = {'972546': ('pdgo_g1', 'pdgo_g5', 'Y1_g3', 'Y1_g7'), '972794': ('pdgo', 'pdgo', 'Y1', 'Y1'), '973004': ('pdgoA', 'pdgoA', 'Y1', 'Y1')}
def rows(job):
    out = collections.defaultdict(dict); sc = None
    for l in open(f'results/g3/ac_{job}/rates.txt'):
        m = re.match(r'##### \((\w)\)', l)
        if m: sc = m.group(1); continue
        p = [x.strip() for x in l.split('|')]
        if len(p) > 11 and re.match(r'^[\d.]+$', p[2] or ''):
            out[(sc, p[1])][float(p[2])] = (float(p[9]), tuple(int(x) for x in p[11].split('/')), int(p[3]))
    return out
def direction(abc):
    a, b, c = abc; n = a + b + c
    if n == 0: return 'stay(0)'
    if a - (b + c) > K * math.sqrt(n): return 'toY'
    if b - (a + c) > K * math.sqrt(n): return 'toPM'
    return 'stay'
def need(abc, nreq):
    a, b, c = abc; n = a + b + c; d = abs(a - (b + c)) if a > b else abs(b - (a + c))
    if n == 0 or d == 0: return None
    # requests until the expected counts pass the test: counts scale with m requests; (d m/N)^2 > K^2 n m / N  ->  m > K^2 n N / d^2
    return K * K * n * nreq / (d * d)
R = {j: rows(j) for j in JOBS}
for sc, rates in (('a', (8, 11, 12, 13, 14, 15, 16)), ('c', (1.75, 3, 3.5, 4, 4.5, 5))):
    print(f'##### ({sc})')
    for r in rates:
        line = []
        for j, (pa, pc, ya, yc) in JOBS.items():
            pg = (pa, pc)[sc == 'c']; y1 = (ya, yc)[sc == 'c']
            arms = [k for k in R[j] if k[0] == sc]
            pdk = [k for k in arms if k[1] in ('pdgo', 'pdgoA', 'pdgoB', pg)]
            for k in sorted(set(pdk)):
                if r in R[j][k]:
                    att, abc, nreq = R[j][k][r]; nd = need(abc, nreq)
                    line.append(f"{j[-3:]}{k[1][-1] if k[1] in ('pdgoA','pdgoB') else ''} O {att:.3f} {'/'.join(map(str,abc))} {direction(abc)}" + (f" ~{nd:.0f}req" if nd and direction(abc) != 'stay' else ''))
            yk = [k for k in arms if k[1] == y1]
            for k in yk:
                if r in R[j][k]:
                    att, abc, _ = R[j][k][r]; line.append(f"Y1 {att:.3f} {'/'.join(map(str,abc))} {direction(abc)}")
        print(f"r{r}: " + ' | '.join(line))
