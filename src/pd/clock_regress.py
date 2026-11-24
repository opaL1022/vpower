"""clock_regress.py -- is the prefill stretch under concurrency explained by the SM clock (power cap)?
usage: python3 clock_regress.py <run dir> <arm>        (needs <dir>/<arm>.pf.csv from VP_PFLOG and <dir>/gpu.csv)
1. clock alignment: VP_PFLOG times are perf_counter (CLOCK_MONOTONIC), gpu.csv is wall time (1 s samples). The offset
   wall - monotonic is found by maximising the correlation between the gpu.csv power trace and the prefill GPU-busy
   fraction per second (prefill bursts are the power peaks), searched over +-6 s around a coarse offset taken from
   the job .out phase end times, step 0.05 s.
2. per prefill batch: ms per 1k tokens = gpu_ms / (n_tok / 1000); SM clock = mean of the gpu.csv samples taken inside
   [start, end] of the prefill; prefills without such a sample are dropped (1 s sampling -> only a subset).
3. reference = solo prefills (dec_bs == 0, one request), same arm, same run (clock ~ max).
   For each decode-bs bin: observed stretch = median(ms/1k) / ref, clock-predicted stretch = ref_clock / median clock
   CR_OFF=<s> skips the search and uses coarse + <s> (robustness check).
   (if prefill time is proportional to 1/clock), unexplained = observed / predicted.
   Also a per-batch least squares fit ms/1k = a + b * (1000 / MHz) on the load rows (one-request batches with
   1.5k-2.6k tokens to hold the token count fixed)."""
import csv, datetime as dt, glob, re, statistics as st, sys, os

d, arm = sys.argv[1], sys.argv[2]
R = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(open(f"{d}/{arm}.pf.csv"))]
b = {}
for r in R:
    b.setdefault(r["form0"], r)
B = sorted(b.values(), key=lambda x: x["wstart"])
G = []
for r in csv.reader(open(f"{d}/gpu.csv")):
    if not r or r[0].startswith("timestamp"):
        continue
    try:
        G.append((dt.datetime.strptime(r[0].strip(), "%Y/%m/%d %H:%M:%S.%f").timestamp(), float(r[1].split()[0]), float(r[2].split()[0])))
    except Exception:
        pass
# coarse offset: end of the solo phase (job .out) vs the last solo prefill
out = open(glob.glob(f"{d}/*.out")[0]).read()
day = re.search(r"== node \S+ (\d{4}-\d\d-\d\d)", out).group(1)
t_solo = dt.datetime.strptime(day + " " + re.search(rf"{re.escape(arm)}\.solo rc=\d+ (\d\d:\d\d:\d\d)", out).group(1), "%Y-%m-%d %H:%M:%S").timestamp()
solo_rows = [x for x in B if x["dec_bs"] == 0 and x["n_req"] == 1]
run = []
cur = []
for x in B:
    if x["dec_bs"] == 0 and x["n_req"] == 1:
        cur.append(x)
    else:
        if len(cur) > len(run): run = cur
        cur = []
if len(cur) > len(run): run = cur
off0 = t_solo - run[-1]["merge"]
t_lo, t_hi = B[0]["wstart"], B[-1]["gdone"]

import bisect
_IV = sorted((x["gdone"] - x["gpu_ms"] / 1e3, x["gdone"]) for x in B)   # one PD prefill at a time -> disjoint
_AS = [a for a, e in _IV]
_GT = [g[0] for g in G]
_hw = max(0.05, st.median([b - a for a, b in zip(_GT, _GT[1:])]) / 2) if len(_GT) > 2 else 0.5   # half the sampling period

def busy_corr(off):
    xs, ys = [], []
    for t, mhz, w in G:
        m = t - off
        if m < t_lo or m > t_hi:
            continue
        lo, hi = m - _hw, m + _hw
        k = max(0, bisect.bisect_left(_AS, lo) - 1)
        s_ = 0.0
        while k < len(_IV) and _IV[k][0] < hi:
            s_ += max(0.0, min(_IV[k][1], hi) - max(_IV[k][0], lo)); k += 1
        xs.append(s_); ys.append(w)
    if len(xs) < 10:
        return -1
    mx, my = st.mean(xs), st.mean(ys)
    cv = sum((a - mx) * (c - my) for a, c in zip(xs, ys)); vx = sum((a - mx) ** 2 for a in xs); vy = sum((c - my) ** 2 for c in ys)
    return cv / (vx * vy) ** 0.5 if vx and vy else -1

best = (busy_corr(off0 + float(os.environ["CR_OFF"])), off0 + float(os.environ["CR_OFF"])) if os.environ.get("CR_OFF") else max(((busy_corr(off0 + k * 0.05), off0 + k * 0.05) for k in range(-120, 121)))
off = best[1]
print(f"== {d} {arm}: {len(B)} prefill batches; offset wall-mono {off:.2f} s (coarse {off0:.2f}, corr power~prefill-busy {best[0]:.2f})")

def clock_of(x):
    a_, e_ = x["gdone"] - x["gpu_ms"] / 1e3 + off, x["gdone"] + off
    s = [mhz for t, mhz, w in G if a_ <= t <= e_]     # only samples taken while this prefill ran on the GPU
    return st.mean(s) if s else None

for x in B:
    x["mhz"] = clock_of(x); x["mpk"] = x["gpu_ms"] / (x["n_tok"] / 1000)
nall = len(B); B = [x for x in B if x["mhz"] is not None]
run = [x for x in run if x["mhz"] is not None]
print(f"   prefills with a gpu.csv sample inside their GPU span: {len(B)} of {nall}")
ref = [x for x in run if 1500 <= x["n_tok"] <= 2700]
rm, rc = st.median(x["mpk"] for x in ref), st.median(x["mhz"] for x in ref)
print(f"   reference: solo one-request prefills (1.5k-2.7k tokens) n={len(ref)}: {rm:.2f} ms/1k at {rc:.0f} MHz")
print("   | decode bs | n | ms/1k p50 | SM MHz p50 | observed stretch | clock-predicted | unexplained (obs/pred) |")
print("   |--|--:|--:|--:|--:|--:|--:|")
L = [x for x in B if x["dec_bs"] >= 1 and x["n_req"] == 1 and 1500 <= x["n_tok"] <= 2700]
for lo, hi in ((1, 24), (24, 40), (40, 56), (56, 300)):
    s = [x for x in L if lo <= x["dec_bs"] < hi]
    if len(s) < 5:
        continue
    m, c = st.median(x["mpk"] for x in s), st.median(x["mhz"] for x in s)
    print(f"   | {lo}-{hi - 1} | {len(s)} | {m:.2f} | {c:.0f} | x{m / rm:.2f} | x{rc / c:.2f} | x{(m / rm) / (rc / c):.2f} |")
if len(L) > 10:
    xs = [1000 / x["mhz"] for x in L]; ys = [x["mpk"] for x in L]
    mx, my = st.mean(xs), st.mean(ys)
    sl = sum((a - mx) * (c - my) for a, c in zip(xs, ys)) / sum((a - mx) ** 2 for a in xs)
    r = sum((a - mx) * (c - my) for a, c in zip(xs, ys)) / (sum((a - mx) ** 2 for a in xs) * sum((c - my) ** 2 for c in ys)) ** 0.5
    print(f"   per-batch fit on load one-request prefills (n={len(L)}): ms/1k = {my - sl * mx:.2f} + {sl:.2f} x (1000/MHz), r = {r:.2f}; "
          f"pure 1/clock scaling from the solo reference would be 0 + {rm * rc / 1000:.2f} x (1000/MHz)")
