"""ttft_breakdown.py -- per-request TTFT breakdown from VP_PFLOG (pyhook15 overlap loop).
usage: python3 ttft_breakdown.py <arm.pf.csv> [<arm.pf.csv> ...]
Segments (ms, perf_counter clock shared by API server and scheduler):
  recv   = wq - created          (tokenize + API server -> scheduler, incl. waiting for the loop's recv)
  queue  = form0 - wq            (waiting for the single prefill slot)
  form   = form1 - form0         (forming the prefill batch)
  launch = wstart - form1        (worker thread start)
  exec   = gdone - wstart        (prefill launch + GPU execution on the low-priority stream)
  merge  = merge - gdone         (finished prefill waiting for the decode loop to merge it; includes process_batch_result)
  total  = merge - created       (server-side TTFT up to the first token handed to the detokenizer)
Rows are split into phases by decode batch size at merge: solo (dec_bs <= 1 and n_req == 1) vs load (dec_bs >= 8).
"""
import csv, sys, statistics as st

def pct(v, q):
    v = sorted(v); return v[min(len(v) - 1, int(q * len(v)))] if v else float("nan")

for p in sys.argv[1:]:
    rows = list(csv.DictReader(open(p)))
    seen = set(); uniq = []
    for r in rows:
        f = {k: float(v) for k, v in r.items()}
        uniq.append(f)
    ph = {"solo": [r for r in uniq if r["dec_bs"] <= 1 and r["n_req"] == 1],
          "load": [r for r in uniq if r["dec_bs"] >= 8]}
    print(f"== {p}: {len(uniq)} rows")
    for name, R in ph.items():
        if not R:
            continue
        seg = {"recv": [(r["wq"] - r["created"]) * 1e3 for r in R],
               "queue": [(r["form0"] - r["wq"]) * 1e3 for r in R],
               "form": [(r["form1"] - r["form0"]) * 1e3 for r in R],
               "launch": [(r["wstart"] - r["form1"]) * 1e3 for r in R],
               "exec": [(r["gdone"] - r["wstart"]) * 1e3 for r in R],
               "merge": [(r["merge"] - r["gdone"]) * 1e3 for r in R],
               "total": [(r["merge"] - r["created"]) * 1e3 for r in R],
               "gpu_ms": [r["gpu_ms"] for r in R],
               "n_req": [r["n_req"] for r in R], "n_tok": [r["n_tok"] for r in R], "dec_bs": [r["dec_bs"] for r in R]}
        print(f"  {name}: {len(R)} requests")
        print("    seg       mean     p50     p90     p99")
        for k, v in seg.items():
            print(f"    {k:7s} {st.mean(v):8.2f} {pct(v,.5):7.2f} {pct(v,.9):7.2f} {pct(v,.99):7.2f}")
        # prefill GPU time per 1k tokens, per batch (dedupe by form0)
        b = {}
        for r in R:
            b[r["form0"]] = r
        g = [x["gpu_ms"] / (x["n_tok"] / 1000) for x in b.values() if x["n_tok"] > 0]
        print(f"    prefill batches {len(b)}; gpu ms per 1k tokens p50 {pct(g,.5):.2f} mean {st.mean(g):.2f}")


def last_phase(path):
    """rows after the solo phase (first run of >= 30 consecutive solo rows) = the rate run that follows it"""
    R = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(open(path))]
    run = 0
    for i, r in enumerate(R):
        run = run + 1 if (r["dec_bs"] <= 1 and r["n_req"] == 1) else 0
        if run >= 30:
            end = i
    # extend to the end of that run
    while end + 1 < len(R) and R[end + 1]["dec_bs"] <= 1 and R[end + 1]["n_req"] == 1:
        end += 1
    return R[end + 1:]
