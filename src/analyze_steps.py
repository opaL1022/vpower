import csv,statistics as S,sys
def lstsq(X,y):
    k=len(X[0]); A=[[sum(r[i]*r[j] for r in X) for j in range(k)] for i in range(k)]; b=[sum(r[i]*v for r,v in zip(X,y)) for i in range(k)]
    for i in range(k):
        p=A[i][i]
        for j in range(i+1,k):
            f=A[j][i]/p; A[j]=[a-f*c for a,c in zip(A[j],A[i])]; b[j]-=f*b[i]
    x=[0]*k
    for i in reversed(range(k)): x[i]=(b[i]-sum(A[i][j]*x[j] for j in range(i+1,k)))/A[i][i]
    return x
med=S.median
for n in sys.argv[1:]:
    r=[x for x in csv.DictReader(open(n+".steps.csv")) if int(x["bs"])>0][20:]
    rows=[(int(x["bs"]),int(x["seq_sum"])/1e5,int(x["pf_inflight"]),float(x["gpu_ms"]),int(x["sm_mhz"])) for x in r]
    solo=[t for t in rows if t[2]==0]; pf=[t for t in rows if t[2]==1]
    c=lstsq([[1,t[0],t[1]] for t in solo],[t[3] for t in solo])
    pr=lambda t:c[0]+c[1]*t[0]+c[2]*t[1]
    ex=[t[3]-pr(t) for t in pf]; rel=[(t[3]-pr(t))/pr(t) for t in pf]
    rs=[t[3]-pr(t) for t in solo]
    lo=[e for t,e in zip(solo,rs) if t[4]<1900]; hi=[e for t,e in zip(solo,rs) if t[4]>=1900]
    elo=[e for t,e in zip(pf,ex) if t[4]<1900]; ehi=[e for t,e in zip(pf,ex) if t[4]>=1900]
    f=lambda v: f"{med(v):+.2f}(n={len(v)})" if v else "n/a"
    print(f"{n:9s} steps={len(rows)} inflight={100*len(pf)/len(rows):.0f}% bs med={med([t[0] for t in rows]):.0f} gpu solo med={med([t[3] for t in solo]):.1f} w/pf={med([t[3] for t in pf]):.1f} | fit a={c[0]:.2f} per-req={c[1]:.3f} per-100k-tok={c[2]:.2f} | prefill excess={med(ex):+.1f} ms ({100*med(rel):+.0f}%) | clock<1900: solo resid lo {f(lo)} hi {f(hi)}; pf excess lo {f(elo)} hi {f(ehi)}")
