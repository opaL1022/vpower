"""0-SU: client TTFT misses per rate (and per 500-request half, the controller's block size) under three SLO bases:
  own-med : 7.5 x median solo TTFT of the arm's own solo json  (what the controller uses: VP_BWA_SLO_FILE)
  ref-med : 7.5 x median solo TTFT of the scorer's reference solo json
  ref-L   : 7.5 x TTFT_solo(L) of the reference, interpolated in the input length (= score_multi.py v1)
usage: python3 slo_def_check.py <arm json prefix> <ref solo json> <rate> [...]"""
import json, sys, bisect, statistics as st
pre, refp = sys.argv[1], sys.argv[2]
def solo(p):
    s = json.load(open(p))
    pairs = sorted((il, t * 1e3) for il, t in zip(s['input_lens'], s['ttfts']) if t)
    lens = sorted(set(q[0] for q in pairs)); ys = [st.median([t for il, t in pairs if il == L]) for L in lens]
    def ts(L):
        i = bisect.bisect_left(lens, L)
        if i <= 0: return ys[0]
        if i >= len(lens): return ys[-1]
        return ys[i - 1] + (ys[i] - ys[i - 1]) * (L - lens[i - 1]) / (lens[i] - lens[i - 1])
    return st.median([t for _, t in pairs]), ts, lens
om, _, _ = solo(pre + '.solo.json'); rm, rts, rl = solo(refp)
print(f"own solo median {om:.2f} ms (SLO {7.5*om:.1f}); ref solo median {rm:.2f} ms (SLO {7.5*rm:.1f}); ref lengths {rl[0]}..{rl[-1]}")
for r in sys.argv[3:]:
    j = json.load(open(f"{pre}.r{r}.json"))
    c = [(L, t * 1e3) for L, t in zip(j['input_lens'], j['ttfts']) if t]
    def cnt(cc): return (sum(t > 7.5 * om for _, t in cc), sum(t > 7.5 * rm for _, t in cc), sum(t > 7.5 * rts(L) for L, t in cc))
    h = [cnt(c[i:i + 500]) for i in range(0, len(c), 500)]
    print(f"r{r}: own-med / ref-med / ref-L = {'/'.join(map(str, cnt(c)))} of {len(c)}; per 500-block " + ' | '.join('/'.join(map(str, x)) for x in h))
