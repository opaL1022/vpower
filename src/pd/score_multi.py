"""score_multi.py -- goodput of every arm under several SLO families, from bench_serving --output-details JSONs.
usage: python3 score_multi.py <ref solo json (strongest no-spec colocate, same node)> <label>=<glob of rate jsons> [...]
  e.g. mixed4096=results/a0/a0q2a1_855448_g0/mixed4096_p256_v3.r*.json
Per arm and rate, attainment under:
  v1     : SCOREBOARD v1 tight -- TTFT <= 7.5*TTFT_solo(L_in) and TPOT <= 7.5*TPOT_solo (per request; TTFT_solo is
           interpolated linearly in the input length between the solo requests' (L_in, TTFT) pairs when lengths vary)
  sarathi_m : rate-level -- p(TBT over all tokens) <= m*T_iter and median(TTFT - TTFT_solo) < 2 s (queueing proxy);
           p = 90 for the "90%" column, 99 for the "99%" column; m in 2, 3, 5, 10; T_iter = ref solo TPOT p50
  deadline_k : ConfluxServe-style per-token deadlines -- token i due at 7.5*TTFT_solo + (i-1)*k*T_iter; a request
           attains if >= 95% of its tokens are on time; k in 2, 3, 5
  joint  : TTFT tight per request AND p99 TBT (all tokens) <= 5*T_iter at that rate
Env V1_K (default 7.5) rescales v1 only; SARATHI_MS (default "2 3 5 10") picks the Sarathi m list.
Goodput = largest rate with attainment >= 90% (and 99%), linear interpolation between adjacent grid points;
'<x' / '>=x' when the threshold lies outside the grid. Prints one markdown table per SLO family.
TBT=step (env): bench_serving splits a multi-token SSE chunk's gap evenly over its tokens (exactly equal adjacent
  floats). In step mode such runs are merged back into one delivery: the TBT sample is the delivery gap (one per
  step), and every token of the chunk arrives at the chunk's end (deadline family). Default TBT=token keeps the
  bench_serving per-token split. v1 (TPOT = mean) is the same in both modes."""
import bisect, glob, json, os, re, statistics as st, sys

def pct(v, q):
    v = sorted(v); return v[min(len(v) - 1, int(q * len(v)))] if v else float("nan")

ref = json.load(open(sys.argv[1]))
rl = [l for l in ref["itls"] if l]
TPOT_SOLO = pct([sum(l) / len(l) for l in rl], .5) * 1e3
T_ITER = TPOT_SOLO
pairs = sorted((il, t * 1e3) for il, t in zip(ref.get("input_lens", [0] * len(ref["ttfts"])), ref["ttfts"]) if t)
lens = sorted(set(p[0] for p in pairs))
if len(lens) > 1:
    by = {L: st.median([t for il, t in pairs if il == L]) for L in lens}
    xs = lens; ys = [by[L] for L in xs]
    def ttft_solo(L):
        i = bisect.bisect_left(xs, L)
        if i <= 0: return ys[0]
        if i >= len(xs): return ys[-1]
        return ys[i - 1] + (ys[i] - ys[i - 1]) * (L - xs[i - 1]) / (xs[i] - xs[i - 1])
else:
    _t = pct([t for _, t in pairs], .5)
    def ttft_solo(L): return _t

STEP = os.environ.get("TBT", "token") == "step"

def deliveries(l):
    """[(gap, ntok)]: merge runs of exactly-equal adjacent ITL values (one SSE chunk split evenly)"""
    out = []
    for g in l:
        if STEP and out and g == out[-1][2]:
            out[-1] = (out[-1][0] + g, out[-1][1] + 1, g)
        else:
            out.append((g, 1, g))
    return [(a, n) for a, n, _ in out]

def load(j):
    reqs = []
    il = j.get("input_lens") or [0] * len(j["ttfts"])
    for L, t, l in zip(il, j["ttfts"], j["itls"]):
        if not t or not l:
            continue
        reqs.append((L, t * 1e3, [x * 1e3 for x in l], deliveries([x * 1e3 for x in l])))
    return reqs

V1K = float(os.environ.get("V1_K", "7.5"))   # v1 scale (both TTFT and TPOT); 7.5 = SCOREBOARD v1 tight
def att_v1(reqs):
    return sum(1 for L, t, l, _ in reqs if t <= V1K * ttft_solo(L) and sum(l) / len(l) <= V1K * TPOT_SOLO) / len(reqs)

def att_deadline(reqs, k):
    ok = 0
    for L, t, l, dv in reqs:
        dl0 = 7.5 * ttft_solo(L); arr = t; hit = 1 if arr <= dl0 else 0; i = 0
        for g, n in dv:
            arr += g
            for _ in range(n):
                i += 1
                hit += arr <= dl0 + i * k * T_ITER
        ok += hit / (len(l) + 1) >= 0.95
    return ok / len(reqs)

def sarathi_ok(reqs, m, p):
    tbt = [g for _, _, _, dv in reqs for g, _ in dv]
    q = st.median([t - ttft_solo(L) for L, t, _, _ in reqs])
    return pct(tbt, p) <= m * T_ITER and q < 2000, pct(tbt, p) / T_ITER

def joint_att(reqs):
    tbt = [g for _, _, _, dv in reqs for g, _ in dv]
    if pct(tbt, .99) > 5 * T_ITER:
        return 0.0
    return sum(1 for L, t, _, _ in reqs if t <= 7.5 * ttft_solo(L)) / len(reqs)

def crossing(points, thr):
    """points: [(rate, attainment)] sorted; largest rate with attainment >= thr, interpolated"""
    if not points: return "—"
    if points[0][1] < thr: return f"<{points[0][0]:g}"
    for (r0, a0), (r1, a1) in zip(points, points[1:]):
        if a1 < thr:
            return f"{r0 + (r1 - r0) * (a0 - thr) / (a0 - a1):.2f}"
    return f">={points[-1][0]:g}"

arms = {}
for sp in sys.argv[2:]:
    lab, g = sp.split("=", 1)
    pts = []
    for f in glob.glob(g):
        m = re.search(r"\.r([0-9.]+)\.json$", f)
        if m:
            pts.append((float(m.group(1)), load(json.load(open(f)))))
    arms[lab] = sorted(pts)
print(f"v1 k = {V1K:g}")
print(f"TBT mode: {'step (merged deliveries)' if STEP else 'token (bench_serving split)'}")
print(f"ref: TPOT_solo = T_iter = {T_ITER:.2f} ms; TTFT_solo at L = {', '.join(f'{L}: {ttft_solo(L):.0f} ms' for L in (lens or [0]))}")
fams = [("v1 tight", lambda r: att_v1(r))] + [(f"deadline k={k}", (lambda k: lambda r: att_deadline(r, k))(k)) for k in (2, 3, 5)] + [("joint (TTFT tight & p99 TBT<=5*T_iter)", joint_att)]
for name, fn in fams:
    print(f"\n#### {name}\n| arm | goodput 90% | goodput 99% |\n|--|--:|--:|")
    for lab, pts in arms.items():
        a = [(r, fn(rq)) for r, rq in pts]
        print(f"| {lab} | {crossing(a, .9)} | {crossing(a, .99)} |")
for m in [float(x) if '.' in x else int(x) for x in os.environ.get("SARATHI_MS", "2 3 5 10").split()]:
    print(f"\n#### sarathi m={m} (p90 / p99 TBT <= {m}*T_iter, queueing median < 2 s): largest passing rate\n| arm | p90 version | p99 version |\n|--|--:|--:|")
    for lab, pts in arms.items():
        out = []
        for p in (.9, .99):
            ok = [(r, 1.0 if sarathi_ok(rq, m, p)[0] else 0.0) for r, rq in pts]
            out.append(crossing(ok, .5))
        print(f"| {lab} | {out[0]} | {out[1]} |")
if os.environ.get("ATT"):
    print("\n#### attainment per rate (v1 tight / deadline k=3 / joint)\n| arm | rate: v1 / dl3 / joint |\n|--|--|")
    for lab, pts in arms.items():
        print(f"| {lab} | " + "; ".join(f"r{r:g}: {att_v1(rq):.2f} / {att_deadline(rq, 3):.2f} / {joint_att(rq):.2f}" for r, rq in pts) + " |")
