"""Per-rate summary of X3L probe decisions (pyhook45 field xd). usage: python3 x3l_decisions.py <bwa.jsonl> <pk.out>"""
import json,sys,collections
L=['Y1','Y2','Y4','pmoe','pm85','pm70','pm55','pm40','pm@40']
W=[json.loads(x) for x in open(sys.argv[1])]
ends=[]
for l in open(sys.argv[2],errors='ignore'):
    if 'rc=0' in l:
        p=l.split(); nm=p[0][p[0].rfind('.r')+1:] if '.r' in p[0] else p[0].split('.')[-1]
        h,m,s=map(int,p[2].split(':')); ends.append((nm,h*3600+m*60+s))
off=ends[-1][1]+3-W[-1]['t']; prev=ends[0][1]
for nm,e in ends:
    sel=[w for w in W if prev<=w['t']+off<e and w.get('x')]; prev=e
    if not sel: continue
    D=[d for w in sel for d in (w.get('xd') or w['x'].get('xd') or [])]
    # direction: d=-1 lowers reversed index -> toward Y (more prefill share? reversed index 0 = smallest prefill share)
    c=collections.Counter((('toY' if d['d']>0 else 'toPM'), d['why']) for d in D)
    print(f"{nm:6s} resets {sel[0]['x']['r']}->{sel[-1]['x']['r']} decisions {len(D)} " + " ".join(f"{a}/{b}:{v}" for (a,b),v in sorted(c.items())))
    for d in D:
        print("    ", json.dumps({k:d[k] for k in ('r','why','d','i','n','pos','npop','rho','dv','sv','dl','sl','lcb','ucb','fv','fl','Tv','Tl') if k in d}))
