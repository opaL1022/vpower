"""jsrv45: write the controller's SLO file. With a reference solo json (BWA_SLO_REF) the SLO is the scorer's (score_multi.py v1):
TTFT 7.5 x the reference's median solo TTFT per input length (ttft_L, interpolated in L by the hook), TPOT 7.5 x its
T_iter (pct .5 of per-request mean ITL, as score_multi.py). Without it: 7.5 x this arm's own solo medians (jsrv44 behaviour).
usage: python3 slo_ref.py <arm solo json> <out slo json> [ref solo json]"""
import json, statistics as S, sys
def pct(v, q):
    v = sorted(v); return v[min(len(v) - 1, int(q * len(v)))]
own = json.load(open(sys.argv[1])); t = S.median([x for x in own['ttfts'] if x]) * 1e3
v = S.median([S.mean(i) for i in own['itls'] if i]) * 1e3
d = dict(ttft_ms=7.5 * t, tpot_ms=7.5 * v, solo_ttft_ms=t, solo_tpot_ms=v, src="this arm's solo")
if len(sys.argv) > 3 and sys.argv[3]:
    r = json.load(open(sys.argv[3]))
    pairs = [(il, x * 1e3) for il, x in zip(r['input_lens'], r['ttfts']) if x]
    lens = sorted(set(L for L, _ in pairs))
    d.update(ttft_ms=7.5 * S.median([x for _, x in pairs]), tpot_ms=7.5 * pct([sum(i) / len(i) for i in r['itls'] if i], .5) * 1e3,
             ttft_L=[[L, 7.5 * S.median([x for il, x in pairs if il == L])] for L in lens], src="reference solo " + sys.argv[3].rsplit('/', 1)[-1])
json.dump(d, open(sys.argv[2], 'w'))
print('   controller SLO (%s): TTFT %.0f ms TPOT %.1f ms%s' % (d['src'], d['ttft_ms'], d['tpot_ms'],
      (' per length ' + ', '.join('%d: %.0f' % (L, y) for L, y in d['ttft_L'])) if 'ttft_L' in d else ''))
