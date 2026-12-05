import sys, json, statistics as S, collections, random
sys.path.insert(0,'src/pd')
from bwa_ctrl8 import X2
LAD = ["pm@40", "pm40", "pm55", "pm70", "pm85", "pmoe", "Y4", "Y2", "Y1"]; O=5
g, rate, sv, sl = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
D='results/g3/sm_972516'
W=[json.loads(x) for x in open(f'{D}/g{g}/pdpriogo_p256_v3_kE_kL_kI_kV4096_kO_kX4_kC_kcX2.bwa.jsonl')]
W=[w for w in W if w['t']>W[-1]['t']-75]
pools=collections.defaultdict(list)
for w in W: pools[w['rung']].append(w)
print({k:len(v) for k,v in pools.items()})
d=json.load(open(f'{D}/g{g}/pdpriogo_p256_v3_kE_kL_kI_kV4096_kO_kX4_kC_kcX2.{rate}.json'))
pop=[(t*1e3, S.mean(i)*1e3) for t,i,e in zip(d['ttfts'],d['itls'],d['errors']) if not e and i]
c=X2(9,O); ptr=collections.Counter(); _end=c._end
def end(r):
    print(LAD[c.i], c.probe['d'], r, c.probe['pos'], {k:(round(v,3) if isinstance(v,float) else v) for k,v in (c.last or {}).items()})
    _end(r)
c._end=end
for t in range(3000):
    r=LAD[c.cur]
    if r not in pools: r='pmoe'
    w=pools[r][ptr[r]%len(pools[r])]; ptr[r]+=1
    tv,tl=(w['tv'],w['tl']) if w['cont'] and w.get('tv') and w.get('tl') else (None,None)
    c.observe(tv,tl,pop,sv,sl,rho=w['bp']/(w['dt']*1e3),head=w['head'],gap=w['raw'][0])
print('guards',c.guards,'resets',c.resets)
