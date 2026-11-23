#!/usr/bin/env python3
"""Summarise probe1: mean of each sensor per segment, skipping the first 2 s of each."""
import csv,sys
rows=list(csv.DictReader(open(sys.argv[1])));marks=[l.split() for l in open(sys.argv[2])]
for (t,n),(t2,_) in zip(marks,marks[1:]):
    t,t2=float(t),float(t2);s=[r for r in rows if t+2<float(r['t_s'])<t2]
    print(n.ljust(10),len(s),*(f"{k}={sum(float(r[k]) for r in s)/max(1,len(s)):.1f}" for k in rows[0] if k!='t_s'))
    # step response of PPT: time to reach 90% of segment mean
    if s:
        e=sum(float(r['ppt_w']) for r in s)/len(s); b=[r for r in rows if t-1<float(r['t_s'])<t]
        b0=sum(float(r['ppt_w']) for r in b)/max(1,len(b))
        for r in rows:
            if float(r['t_s'])>t and abs(float(r['ppt_w'])-e)<0.1*abs(e-b0): print('   t90 ppt',round(float(r['t_s'])-t,2));break
