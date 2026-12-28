"""stepcopy_s49.py -- post-hoc: does the scheduler stream (49 in job 1148415; stream ids are hard-coded: 16 decode, 29 prefill) delay decode? usage: python3 stepcopy_s49.py <window>.sqlite"""
import sqlite3,sys,collections,bisect,statistics as st
c=sqlite3.connect(sys.argv[1]); q=lambda s:c.execute(s).fetchall(); N=dict(q("select id,value from StringIds"))
api=dict(q("select correlationId,min(start) from CUPTI_ACTIVITY_KIND_RUNTIME group by correlationId"))
X=[(s,e,sid,N[n],bool(g),cor) for s,e,sid,n,g,cor in q("select start,end,streamId,shortName,graphNodeId,correlationId from CUPTI_ACTIVITY_KIND_KERNEL where streamId in (16,49,29)")]+[(s,e,sid,"memcpy%d"%k,bool(g),cor) for s,e,sid,k,g,cor in q("select start,end,streamId,copyKind,graphNodeId,correlationId from CUPTI_ACTIVITY_KIND_MEMCPY where streamId in (16,49,29)")]
by=collections.defaultdict(list); [by[x[2]].append(x) for x in X]; [v.sort() for v in by.values()]
steps=sum("fused_moe" in x[3] for x in by[16])/96
print(sys.argv[1][-12:],"stream 49 ops:",collections.Counter(x[3][:30] for x in by[49]).most_common(6))
P=[x for x in by[29] if x[1]-x[0]>2000]; ps=[x[0] for x in P]
D=by[16]; ds=[x[0] for x in D]; w49=[]; indec=0; hit=0; own=[]
for i,x in enumerate(by[49]):
    if x[3]!="memcpy8": continue
    r=max(by[49][i-1][1] if i else 0,api.get(x[5],0)); w=(x[0]-r)/1e3; w49.append(w)
    if w>50:
        j=bisect.bisect_right(ps,r)-1; hit+= j>=0 and P[j][1]>r and abs(x[0]-P[j][1])<20000
print("  memcpy wait on 49: mean %.0f p50 %.0f max %.0f us; long ones %d, released at the end of the prefill kernel met %d"%(st.mean(w49),st.median(w49),max(w49),sum(w>50 for w in w49),hit))
# does decode wait for stream 49? first decode ops of every step = first op after the previous step last fused_moe + sampling: take all eager ops and the first graph op after an eager op
fw=[]; blocked=0
E49=[x[1] for x in by[49]]
for i,x in enumerate(D):
    if i and ((not x[4]) or (x[4] and not D[i-1][4])):
        r=max(D[i-1][1],api.get(x[5],0)); w=max(0,x[0]-r)/1e3; fw.append(w)
        j=bisect.bisect_right(E49,x[0])-1
        if w>20 and j>=0 and E49[j]>r and x[0]-E49[j]<10000: blocked+=w
print("  waits of all decode ops outside the graph + first graph op: %.3f ms / step; of these starting right after a stream-49 op finished: %.3f ms / step"%(sum(fw)/1e3/steps,blocked/1e3/steps))
g=[]; 
for i,x in enumerate(D):
    if i and not x[4] and D[i-1][4]: g.append((api.get(x[5],0)-D[i-1][1])/1e3)
print("  first eager op of a step: API call minus end of previous decode graph, p50 %.0f us (negative = queued ahead)"%st.median(g))
