"""mps_an.py -- summarise mps_bench.py output (results/<dir>/mb.jsonl + slurm.out) and apply the pre-registered criteria
(pd/MEASURE.md "一個 process 對兩個 process（MPS）"). Medians over reps; every ratio is within the same job.
usage: python mps_an.py RESULT_DIR
"""
import json, os, statistics, sys
from collections import defaultdict

d = sys.argv[1]
rows = [json.loads(l) for l in open(os.path.join(d, "mb.jsonl")) if l.strip()]
G = defaultdict(list)
for r in rows:
    if r.get("label") == "ipc":
        print(f"ipc sess={r['sess']} ok={r.get('ok')} open_ms={r.get('open_ms')} first_read_ms={r.get('first_read_ms')} err={r.get('err')}")
        continue
    G[(r["sess"], r["label"], r.get("pk"))].append(r)
def med(rs, k):
    v = [r[k] for r in rs if r.get(k) is not None]
    return statistics.median(v) if v else None
def rng(rs, k):
    v = [r[k] for r in rs if r.get(k) is not None]
    return (max(v) - min(v)) if len(v) > 1 else None
KEYS = ["lat_p50", "lat_p90", "lat_p99", "react_p50", "react_p99", "pre_span_per_call", "pre_call_p50", "pre_gap_p50", "clk_MHz_p50",
        "clk_MHz_min", "overlap", "smi_MHz", "power_W"]
S = {}
print("\n| sess | arm | prefill | n | " + " | ".join(KEYS) + " | p99 range lat/react | bad | dec_bit | stopped |")
print("|" + "--|" * (len(KEYS) + 8))
for key in sorted(G, key=lambda k: (k[0], str(k[2]), k[1])):
    rs = G[key]; S[key] = {k: med(rs, k) for k in KEYS}
    f = lambda v: "—" if v is None else (f"{v:.3f}" if k == "overlap" else f"{v:.1f}")
    cells = []
    for k in KEYS: cells.append(f(S[key][k]))
    bad = sum(r.get("n_bad", 0) or 0 for r in rs); db = all(r.get("dec_bitwise", True) for r in rs)
    st = ",".join(sorted({str(r.get("stopped_by")) + ("/" + str(r.get("p_stopped_by")) if r.get("p_stopped_by") else "") for r in rs}))
    rl, rr = rng(rs, "lat_p99"), rng(rs, "react_p99")
    print(f"| {key[0]} | {key[1]} | {key[2]} | {len(rs)} | " + " | ".join(cells) + f" | {rl if rl is None else round(rl,1)}/{rr if rr is None else round(rr,1)} | {bad} | {db} | {st} |")

def g(sess, lab, pk, k):
    return S.get((sess, lab, pk), {}).get(k)
def ratio(a, b): return None if (a is None or b is None or b == 0) else a / b
PKS = sorted({k[2] for k in G if k[2]})
print("\n== ratios (median over reps; decode p99 in us)")
for pk in PKS:
    out = []
    for m in ("react_p99", "lat_p99"):
        c1, c0, c1m, m1, m0, m1lo, t1 = (g("one", "C1", pk, m), g("one", "C0", pk, m), g("mps", "C1m", pk, m), g("mps", "M1", pk, m),
                                         g("mps", "M0", pk, m), g("mps", "M1lo", pk, m), g("one", "T1", pk, m))
        out.append(f"{m}: C1 {c1} C0 {c0} C1m {c1m} M1 {m1} M0 {m0} M1lo {m1lo} T1 {t1} | C0/C1 {ratio(c0, c1)} M1/C1m {ratio(m1, c1m)} "
                   f"M1/C1 {ratio(m1, c1)} M0/M1 {ratio(m0, m1)} M1lo/M1 {ratio(m1lo, m1)}")
    ps = [(f"{s_}:{lab}", g(s_, lab, pk, "pre_span_per_call")) for (s_, lab) in (("one", "soloP"), ("mps", "soloP"), ("one", "C1"), ("one", "C0"),
                                                                              ("mps", "C1m"), ("mps", "M1"), ("mps", "M0"), ("one", "T1"))]
    print(f"-- {pk}\n   " + "\n   ".join(out) + "\n   prefill us/call: " + ", ".join(f"{l}={v and round(v, 1)}" for (l, v) in ps))

print("\n== pre-registered verdicts")
def within(a, b, rel, abs_us=0.0):
    return a is not None and b is not None and a <= b * (1 + rel) + abs_us
for pk in PKS:
    r = {}
    for m in ("react_p99", "lat_p99"):
        r[m] = dict(C1=g("one", "C1", pk, m), C0=g("one", "C0", pk, m), C1m=g("mps", "C1m", pk, m), M1=g("mps", "M1", pk, m), M0=g("mps", "M0", pk, m))
    P0 = (ratio(r["react_p99"]["C0"], r["react_p99"]["C1"]) or 0) >= 1.5 or (ratio(r["lat_p99"]["C0"], r["lat_p99"]["C1"]) or 0) >= 1.3
    P1a = all(within(r[m]["M1"], r[m]["C1m"], 0.10, 10.0) for m in r)
    P1b = (ratio(r["react_p99"]["M0"], r["react_p99"]["M1"]) or 0) >= 1.5 or (ratio(r["lat_p99"]["M0"], r["lat_p99"]["M1"]) or 0) >= 1.3
    P2 = all(r[m]["M1"] is not None and r[m]["M0"] is not None and abs(r[m]["M1"] / r[m]["M0"] - 1) <= 0.10 for m in r)
    v = ("priority irrelevant for this load even in one process (P0 fails) -> factor 1 undecidable here" if not P0 else
         "PRIORITY CROSSES MPS CLIENTS (P1)" if (P1a and P1b) else
         "PRIORITY DOES NOT CROSS (P2): two processes lose decode protection" if P2 else "partial / in between")
    print(f"{pk}: P0={P0} P1a={P1a} P1b={P1b} P2={P2} -> {v}" + ("   [judge load]" if pk == "moe" else "   [secondary]"))
print("MPS overhead: soloD lat_p50 mps/one", ratio(g("mps", "soloD", None, "lat_p50"), g("one", "soloD", None, "lat_p50")),
      "| react_p50", ratio(g("mps", "soloD", None, "react_p50"), g("one", "soloD", None, "react_p50")))
for pk in PKS:
    print(f"   soloP {pk} span mps/one", ratio(g("mps", "soloP", pk, "pre_span_per_call"), g("one", "soloP", pk, "pre_span_per_call")),
          "| C1m/C1 react_p99", ratio(g("mps", "C1m", pk, "react_p99"), g("one", "C1", pk, "react_p99")),
          "lat_p99", ratio(g("mps", "C1m", pk, "lat_p99"), g("one", "C1", pk, "lat_p99")),
          "| prefill M1/C1 span", ratio(g("mps", "M1", pk, "pre_span_per_call"), g("one", "C1", pk, "pre_span_per_call")),
          "M1/C1m", ratio(g("mps", "M1", pk, "pre_span_per_call"), g("mps", "C1m", pk, "pre_span_per_call")))
# worker info lines (priority ranges, SM count, memory, numerics hashes) from slurm.out / coordinator log
for fn in ("mb.log", "slurm.out"):
    p = os.path.join(d, fn)
    if os.path.exists(p):
        print(f"\n== worker info ({fn})")
        for line in open(p):
            if " ready {" in line or "mps client" in line or "mps server" in line or "SESSION ERROR" in line or "mps daemon" in line:
                print("  " + line.strip()[:600])
        break
