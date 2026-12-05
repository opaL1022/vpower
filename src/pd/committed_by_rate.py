"""Committed-rung dwell per rate for X-controllers (x.i, reversed ladder index), plus guard/accept counts.
usage: python3 committed_by_rate.py <bwa.jsonl> <pk.out>"""
import json,sys,collections
L=['Y1','Y2','Y4','pmoe','pm85','pm70','pm55','pm40','pm@40']
f,pk=sys.argv[1],sys.argv[2]
W=[json.loads(x) for x in open(f)]
ends=[]
for l in open(pk,errors='ignore'):
    if 'rc=0' in l:
        p=l.split(); nm=p[0][p[0].rfind('.r')+1:] if '.r' in p[0] else p[0].split('.')[-1]
        h,m,s=map(int,p[2].split(':')); ends.append((nm,h*3600+m*60+s))
off=ends[-1][1]+3-W[-1]['t']; prev=ends[0][1]
for nm,e in ends:
    sel=[w for w in W if prev<=w['t']+off<e and w.get('x')]; prev=e
    if not sel: continue
    c=collections.Counter(L[len(L)-1-w['x']['i']] for w in sel); n=len(sel)
    pr=sum(1 for w in sel if w['x']['probe'])/n
    blk=sum(1 for w in sel if any(w['x']['blk']))/n
    print(f"{nm:6s} win {n:5d} committed " + " ".join(f"{k}:{100*v/n:.0f}" for k,v in c.most_common(5)) + f" | probing {100*pr:.0f}% blocked {100*blk:.0f}% acc {sel[-1]['x']['a']}")
