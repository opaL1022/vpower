"""pp_util.py -- per-phase mean utilization.gpu / power of each GPU, from a jsrv_pp gpu.csv and the jsrv .out phase lines.
usage: python3 pp_util.py <OUT dir (has gpu.csv)> <jsrv .out file> <arm>
A phase window = [end of the previous bench line, end of this bench line] (bench lines: '   <arm>.<phase> rc=N HH:MM:SS ...').
utilization.gpu is NVML's 'kernel active in the last sample period' share -- coarse (any kernel on any SM counts as busy),
so it bounds idle time (bubble) from above, not SM occupancy."""
import csv, re, sys, collections, datetime as dt
out_dir, outf, arm = sys.argv[1:4]
rows = []
with open(f"{out_dir}/gpu.csv") as f:
    r = csv.reader(f); hdr = [h.strip() for h in next(r)]
    for x in r:
        if len(x) != len(hdr): continue
        d = dict(zip(hdr, [v.strip() for v in x]))
        try:
            t = dt.datetime.strptime(d["timestamp"], "%Y/%m/%d %H:%M:%S.%f")
            rows.append((t, int(d["index"]), float(d["utilization.gpu [%]"].split()[0]), float(d["power.draw [W]"].split()[0])))
        except Exception:
            pass
if not rows: sys.exit("no gpu rows")
day = rows[0][0].date()
ph = []
for l in open(outf, errors="replace"):
    m = re.match(rf"\s+{re.escape(arm)}\.(\S+) rc=\d+ (\d\d:\d\d:\d\d)", l)
    if m: ph.append((m.group(1), dt.datetime.combine(day, dt.time.fromisoformat(m.group(2)))))
prev = None
print(f"| phase | " + " | ".join(f"util GPU{i} % | W GPU{i}" for i in sorted({x[1] for x in rows})) + " |")
for name, end in ph:
    if prev is not None and name not in ("warm", "solo"):
        acc = collections.defaultdict(list)
        for t, i, u, w in rows:
            if prev + dt.timedelta(seconds=5) <= t <= end - dt.timedelta(seconds=5): acc[i].append((u, w))
        cells = []
        for i in sorted(acc):
            us = [a for a, _ in acc[i]]; ws = [b for _, b in acc[i]]
            cells += [f"{sum(us)/len(us):.1f}", f"{sum(ws)/len(ws):.0f}"]
        print(f"| {name} | " + " | ".join(cells) + " |")
    prev = end
