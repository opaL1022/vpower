"""0-SU replay of the X1 load detector on logged origin windows: original SE vs autocorrelation-corrected SE (12-05).
Feeds the non-probe windows' (gap, T_l) of an X3/X3L log, in order, to both detectors; counts resets per rate segment.
Corrected SE: Var(block mean of m) = s^2/m x VIF, VIF = 1 + 2 sum_{k=1}^{m-1} (1 - k/m) r_k, r_k = lag-k autocorrelation of the
reference series since the last reset (estimated once n >= 2m; floor 1). No new constant: r_k is measured.
usage: python3 detector_replay.py <bwa.jsonl> <pk.out>"""
import json, sys, math
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from bwa_ctrl7 import X1

def vif(xs, m):
    """residuals de-meaned per consecutive m-block (a level shift between blocks -- the thing being tested -- does not
    inflate r_k); lag-k products only within a block."""
    n = len(xs) - len(xs) % m
    if n < 2 * m: return 1.0
    res = []
    for i in range(0, n, m):
        blk = xs[i:i + m]; mu = sum(blk) / m; res.append([x - mu for x in blk])
    v = sum(x * x for blk in res for x in blk)
    if v <= 0: return 1.0
    s = 1.0
    for k in range(1, m):
        c = sum(blk[i] * blk[i + k] for blk in res for i in range(m - k))
        s += 2 * (1 - k / m) * (c / v) * (len(res) * m) / (len(res) * (m - k))   # per-pair average, not diluted by fewer pairs
    return max(1.0, s)

def check(ref, zdet, corr):
    n = len(ref); m = 8
    while 2 * m <= n:
        if n % m == 0:
            for j in (0, 1):
                xs = [x[j] for x in ref]
                a = xs[n - 2 * m:n - m]; b = xs[n - m:]
                ma, mb = sum(a) / m, sum(b) / m
                va = sum((x - ma) ** 2 for x in a) / (m - 1); vb = sum((x - mb) ** 2 for x in b) / (m - 1)
                se = math.sqrt((va + vb) / m * (vif(xs, m) if corr else 1.0))
                if abs(mb - ma) > zdet * se:
                    return True
        m *= 2
    return False

if __name__ == "__main__":
    f, pk = sys.argv[1], sys.argv[2]
    W = [json.loads(x) for x in open(f)]
    ends = []
    for l in open(pk, errors='ignore'):
        if 'rc=0' in l:
            p = l.split(); nm = p[0][p[0].rfind('.r') + 1:] if '.r' in p[0] else 'solo'
            h, mm, s = map(int, p[2].split(':')); ends.append((nm, h * 3600 + mm * 60 + s))
    off = ends[-1][1] + 3 - W[-1]['t']
    zdet = X1(9, 5).zdet
    seq = []
    for w in W:
        x = w.get('x')
        if x and not x['probe'] and w['tl'] is not None and w['raw'][0] is not None and w['tv'] is not None:
            seq.append((w['t'] + off, (w['raw'][0], w['tl'])))
    for corr in (False, True):
        ref = []; cnt = {}; k = 0
        for t, v in seq:
            while k < len(ends) - 1 and t >= ends[k][1]: k += 1
            nm = ends[k][0]
            ref.append(v)
            if check(ref, zdet, corr):
                cnt[nm] = cnt.get(nm, 0) + 1; ref = []
            if len(ref) > 4000: ref = ref[-2000:]
        print(("corrected" if corr else "original "), " ".join(f"{nm}:{cnt.get(nm, 0)}" for nm, _ in ends))
