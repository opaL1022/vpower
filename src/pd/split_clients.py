"""split_clients.py -- split one bench phase over N parallel bench_serving clients (pd/MULTIGPU_4GPU_COMPARE.md section 9.5).
One arrival process is built first, then its requests are dealt round robin (request j -> client j mod N); every client keeps
the absolute arrival times of its requests (clienthook53 VP_ARRIVALS / VP_T0), so the union of the N clients is exactly that
process -- no per-client regeneration.
  Poisson rate point: arrival times = cumulative Exp(1/rate) gaps, np.random.RandomState(seed), first request at 0.
  Phase-shift trace : arrival times from the trace's own ph_times.json (built once by mk_phase_trace.py).
Requests are the first n entries of the dataset file, in file order (clients run with VP_NO_SHUFFLE=1).
usage: python split_clients.py <dataset json> <n> <N> <out prefix> rate=<r> seed=<s> | times=<ph_times.json>
writes <prefix>.c<i>.json (dataset subset), <prefix>.c<i>.t.json (arrival offsets, s), <prefix>.split.json (n, N, rule, span)"""
import json, sys
import numpy as np
ds, n, N, pre = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
kw = dict(a.split("=", 1) for a in sys.argv[5:])
D = json.load(open(ds))
assert len(D) >= n, f"{ds}: {len(D)} entries < {n}"
D = D[:n]
if "times" in kw:
    T = [float(x) for x in json.load(open(kw["times"]))]
    assert len(T) == n, f"times {len(T)} != n {n}"
    src = f"times {kw['times'].rsplit('/', 1)[-1]}"
else:
    r = float(kw["rate"]); rs = np.random.RandomState(int(kw["seed"]))
    g = rs.exponential(1.0 / r, n - 1)
    T = [0.0] + list(np.cumsum(g))
    src = f"Poisson rate {r:g} seed {kw['seed']}"
assert all(b >= a for a, b in zip(T, T[1:])), "arrival times not sorted"
for i in range(N):
    json.dump(D[i::N], open(f"{pre}.c{i}.json", "w"))
    json.dump([round(t, 6) for t in T[i::N]], open(f"{pre}.c{i}.t.json", "w"))
meta = {"n": n, "N": N, "rule": "round robin j -> j mod N", "source": src, "span_s": T[-1], "mean_rate": (n - 1) / T[-1] if T[-1] else None}
json.dump(meta, open(f"{pre}.split.json", "w"))
print(f"split {n} requests over {N} clients ({src}): span {T[-1]:.1f} s, mean rate {meta['mean_rate']:.3f}/s, per client {[len(D[i::N]) for i in range(N)]}")
