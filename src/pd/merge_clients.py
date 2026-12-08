"""merge_clients.py -- merge the N per-client bench_serving outputs of one phase back into one bench_serving-style json, in the
original request order (client i's k-th request = request i + k*N), so mg_cmp4 / score_multi read it unchanged.
Recomputed aggregates: completed, duration (= last client's end - common t0; ends from the clienthook53 client logs: start +
that client's duration), request / output throughput, TTFT p50 / p90 / p99, TPOT p50, ITL p99. Adds "clients" (per-client
counts, lateness) and "lateness_max_s". Exit 1 if any count differs from the split (requests lost or duplicated).
usage: python merge_clients.py <prefix> <out json>   (also writes <out json minus .json>.bench.log with bench_serving-style lines)"""
import json, sys, statistics as st
pre, out = sys.argv[1], sys.argv[2]
S = json.load(open(f"{pre}.split.json")); N, n = S["N"], S["n"]
C, L, bad = [], [], []
for i in range(N):
    js = [json.loads(l) for l in open(f"{pre}.c{i}.out.json") if l.strip()]
    C.append(js[-1]); L.append(json.load(open(f"{pre}.c{i}.hook.json")))
    want = len(range(i, n, N))
    if len(C[i]["ttfts"]) != want or L[i]["sent"] != want:
        bad.append(f"client {i}: {len(C[i]['ttfts'])} results / {L[i]['sent']} sent, expected {want}")
FIELDS = [k for k, v in C[0].items() if isinstance(v, list) and len(v) == len(C[0]["ttfts"])]
M = {k: [None] * n for k in FIELDS}
for i, c in enumerate(C):
    for k in FIELDS:
        for j, v in enumerate(c[k]):
            M[k][i + j * N] = v
ok = [j for j in range(n) if M["ttfts"][j] and M["itls"][j] is not None and not (M.get("errors") or [""] * n)[j]]
t0 = L[0]["t0"]
dur = max(l["start"] + c["duration"] for l, c in zip(L, C)) - t0
pct = lambda v, q: sorted(v)[min(len(v) - 1, int(q * len(v)))] if v else float("nan")
tt = [M["ttfts"][j] * 1e3 for j in ok]
tp = [st.mean(M["itls"][j]) * 1e3 for j in ok if M["itls"][j]]
itl = [x * 1e3 for j in ok for x in M["itls"][j]]
outtok = sum(M["output_lens"][j] for j in ok)
R = dict(M)
R.update(completed=len(ok), duration=dur, request_throughput=len(ok) / dur, output_throughput=outtok / dur,
         median_ttft_ms=pct(tt, .5), p90_ttft_ms=pct(tt, .9), p99_ttft_ms=pct(tt, .99), median_tpot_ms=pct(tp, .5),
         p99_itl_ms=pct(itl, .99), request_rate=S.get("mean_rate"),
         clients=[{"n": len(c["ttfts"]), "completed": c.get("completed"), **{k: l[k] for k in ("late_start", "late_p50", "late_p99", "late_max")}} for c, l in zip(C, L)],
         lateness_max_s=max(l["late_max"] or 0 for l in L), split=S, t0=t0)
json.dump(R, open(out, "w"))
with open(out[:-5] + ".bench.log", "w") as f:
    f.write(f"merged {N} clients: {len(ok)} / {n} completed, duration {dur:.2f} s, send lateness max {R['lateness_max_s'] * 1e3:.1f} ms\n"
            f"Output token throughput (tok/s): {R['output_throughput']:.2f}\nMedian TTFT (ms): {R['median_ttft_ms']:.2f}\n"
            f"Median TPOT (ms): {R['median_tpot_ms']:.2f}\nP99 ITL (ms): {R['p99_itl_ms']:.2f}\n" + "".join(f"MERGE ERROR {b}\n" for b in bad))
print(open(out[:-5] + ".bench.log").read(), end="")
sys.exit(1 if bad else 0)
