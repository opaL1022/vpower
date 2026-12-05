import json,sys,collections,datetime as D
f,pk=sys.argv[1],sys.argv[2]
W=[json.loads(x) for x in open(f)]
ends=[]
for l in open(pk,errors='ignore'):
    if 'rc=0' in l:
        p=l.split(); nm=p[0].split('.',1)[1] if '.' in p[0] else p[0]
        nm=p[0][p[0].rfind('.r')+1:] if '.r' in p[0] else p[0].split('.')[-1]
        h,m,s=map(int,p[2].split(':')); ends.append((nm,h*3600+m*60+s))
off=ends[-1][1]+3-W[-1]['t']
prev=ends[0][1]
for nm,e in ends:
    sel=[w for w in W if prev<=w['t']+off<e]; prev=e
    if not sel: continue
    c=collections.Counter(w['rung'] for w in sel); n=len(sel)
    cont=[w for w in sel if w['cont']]
    wl=[w['w'] for w in sel if w.get('tv') is not None]
    B=sel[-1].get('B')
    print(f"{nm:6s} win {n:5d} cont {len(cont):5d} rungs " + " ".join(f"{k}:{100*v/n:.0f}" for k,v in c.most_common(5)) + f" | w last {[round(x,3) for x in wl[-1]] if wl else None} B {B}")
