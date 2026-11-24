"""energy_model.py -- energy per request from serving runs (0 SU; re-reads existing results).
usage: python3 energy_model.py <run dir> [<run dir> ...]      (dirs of jsrv*/a0srv* arms: gpu.csv + <arm>.r<rate>.json + *.out)
For every rate phase r<rate> of every arm in a dir:
  window   = [end of the previous phase + 8 s, end of this phase - 2 s]  (phase end times from the job .out "rc=" lines)
  P        = mean nvidia-smi power.draw in the window (1 s sampling), capfrac = share of samples with power >= 680 W
  thr      = completed / duration (req/s, from the bench json), J/req = P / thr
Model per arm: P(r) = P0 + e * r fitted on the uncapped phases (mean P < 650 W); e = marginal J per request;
r_cap = (700 W - P0) / e = rate at which the 700 W power limit is reached.
Prediction: under the power cap, the PD/mixed capacity (and goodput, if it is power-bound) ratio ~ e_mixed / e_PD."""
import csv, datetime as dt, glob, json, re, statistics as st, sys, os

def gpu_rows(d):
    g = []
    for r in csv.reader(open(f"{d}/gpu.csv")):
        if not r or r[0].startswith("timestamp"):
            continue
        try:
            g.append((dt.datetime.strptime(r[0].strip(), "%Y/%m/%d %H:%M:%S.%f"), float(r[2].split()[0])))
        except Exception:
            pass
    return g

def phases(d):
    out = open(glob.glob(f"{d}/*.out")[0]).read()
    day = re.search(r"== node \S+ (\d{4}-\d\d-\d\d)", out).group(1)
    ev = re.findall(r"^\s+(\S+)\.(warm|solo|r[0-9.]+|c\d+) rc=\d+ (\d\d:\d\d:\d\d)", out, re.M)
    res = {}
    prev = {}
    for arm, ph, t in ev:
        tt = dt.datetime.strptime(day + " " + t, "%Y-%m-%d %H:%M:%S")
        if ph.startswith("r") and arm in prev:
            res.setdefault(arm, []).append((float(ph[1:]), prev[arm], tt))
        prev[arm] = tt
    return res

def fit(pts):
    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
    if len(pts) < 2:
        return None
    mx, my = st.mean(xs), st.mean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        return None
    e = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    return my - e * mx, e

rows = []
for d in sys.argv[1:]:
    g = gpu_rows(d)
    for arm, ph in phases(d).items():
        pts = []
        for r, t0, t1 in ph:
            w = [p for t, p in g if t0 + dt.timedelta(seconds=8) <= t <= t1 - dt.timedelta(seconds=2)]
            f = f"{d}/{arm}.r{r:g}.json"
            if not w or not os.path.exists(f):
                continue
            j = json.load(open(f))
            thr = j["completed"] / j["duration"]
            P = st.mean(w); cap = sum(1 for p in w if p >= 680) / len(w)
            rows.append((os.path.basename(d), arm, r, P, cap, thr, P / thr))
            pts.append((thr, P, cap))
        unc = [(x, y) for x, y, c in pts if y < 650]
        fr = fit(unc)
        if fr:
            P0, e = fr
            rows.append((os.path.basename(d), arm, "fit", P0, None, e, (700 - P0) / e if e > 0 else float("nan")))

print("| dir | arm | rate | P mean W | share >= 680 W | completed req/s | J/req |")
print("|--|--|--:|--:|--:|--:|--:|")
for r in rows:
    if r[2] == "fit":
        continue
    print(f"| {r[0]} | {r[1]} | {r[2]:g} | {r[3]:.0f} | {r[4]:.0%} | {r[5]:.2f} | {r[6]:.1f} |")
print()
print("| dir | arm | P0 W (fit) | marginal J/req e | r_cap = (700-P0)/e req/s |")
print("|--|--|--:|--:|--:|")
for r in rows:
    if r[2] == "fit":
        print(f"| {r[0]} | {r[1]} | {r[3]:.0f} | {r[5]:.1f} | {r[6]:.1f} |")
