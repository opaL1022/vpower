import glob,re,collections,os,sys
for f in sorted(glob.glob(sys.argv[1]+"/bw2s?1_*_?/*_kd*_cg1.server.log")):
    t=open(f,errors="replace").read().replace("\r","\n")
    arm=os.path.basename(f).split("_kC_")[1].replace(".server.log","")
    wl=f.split("/")[-2][4]
    rung={r:re.findall(r"\[vp_tp2 r%s\] bwa rung -> (\d+) at iteration (\d+)"%r,t) for r in "01"}
    y=collections.defaultdict(list)
    for n,v in re.findall(r"\[vp_pdmux\] prefill launches (\d+) boosted \d+ decode yields (\d+)",t): y[n].append(v)
    ybad=[n for n,v in y.items() if len(set(v))>1 or len(v)!=2]
    c=dict(hang=t.count("] HANG:"),mism=t.count("RANK MISMATCH"),cross=t.count("CROSS:"),siteerr=t.count("Error in sitecustomize"),
           nocon=t.count("[vp_bwa r1] rank 1: no controller"),con=len(re.findall(r"\[vp_bwa r0\] pacing at layer.*controller",t)))
    lastn=max((int(n) for n in y),default=-1)
    print(f"{wl} {arm:10s} rungs r0={len(rung['0'])} r1={len(rung['1'])} same={rung['0']==rung['1']} first={rung['0'][:1]} "
          f"yields-by-N pairs={len(y)} bad={len(ybad)} lastN={lastn} y={y.get(str(lastn))} {c}")
