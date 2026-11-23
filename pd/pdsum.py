#!/usr/bin/env python3
"""pdsum.py -- quick descriptive summary of raw pdbench JSONL files (NOT the frozen scoreboard; see pdscore.py).
usage: pdsum.py [--trim 0.1] file.jsonl ...
Per file: n ok/err, achieved output tok/s over the measured window, TTFT p50/p90/p99, ITL (chunk gaps) p50/p90/p99,
mean-TPOT p50/p90, queue (TTFT - server prompt_ms) p50, held-token fraction (tokens_predicted vs streamed chunks).
"""
import json, sys

def pct(v, p):
    if not v:
        return float("nan")
    v = sorted(v)
    k = (len(v) - 1) * p
    f = int(k); c = min(f + 1, len(v) - 1)
    return v[f] + (v[c] - v[f]) * (k - f)

def load(fn):
    hdr, recs = None, []
    for l in open(fn):
        d = json.loads(l)
        if d.get("header"):
            hdr = d
        elif "i" in d:
            recs.append(d)
    return hdr, recs

def summarize(fn, trim):
    hdr, recs = load(fn)
    recs.sort(key=lambda r: r["arrival"])
    n = len(recs); k = int(n * trim)
    win = recs[k:n - k] if n - 2 * k > 0 else recs
    ok = [r for r in win if not r["err"] and r["chunks"] and r["final"]]
    ttft = [r["chunks"][0][0] - r["arrival"] for r in ok]
    itl, tpot, q, held, ntot = [], [], [], 0, 0
    for r in ok:
        ts = [c[0] for c in r["chunks"]]
        itl += [b - a_ for a_, b in zip(ts, ts[1:])]
        tp = r["final"]["tokens_predicted"]
        ntot += tp; held += tp - sum(c[1] for c in r["chunks"])
        if tp > 1:
            tpot.append((ts[-1] - ts[0]) / (tp - 1))
        pm = (r["final"].get("timings") or {}).get("prompt_ms")
        if pm is not None:
            q.append(r["chunks"][0][0] - r["send"] - pm / 1e3)
    # throughput over the window: tokens of window requests / (last done - first arrival of window)
    span = max(r["done"] for r in ok) - min(r["arrival"] for r in ok) if ok else float("nan")
    a = hdr["args"] if hdr else {}
    return (f"{fn.split('/')[-1]:48s} n={len(ok)}/{len(win)} err={len(win)-len(ok)} tok/s={ntot/span:7.1f} "
            f"TTFT p50/90/99={pct(ttft,.5)*1e3:7.0f}/{pct(ttft,.9)*1e3:7.0f}/{pct(ttft,.99)*1e3:7.0f} "
            f"ITL p50/90/99={pct(itl,.5)*1e3:5.1f}/{pct(itl,.9)*1e3:5.1f}/{pct(itl,.99)*1e3:6.1f} "
            f"TPOT p50/90={pct(tpot,.5)*1e3:5.1f}/{pct(tpot,.9)*1e3:5.1f} q50={pct(q,.5)*1e3:6.0f} "
            f"held={held/max(ntot,1)*100:.1f}%")

if __name__ == "__main__":
    args = sys.argv[1:]; trim = 0.0
    if args and args[0] == "--trim":
        trim = float(args[1]); args = args[2:]
    for fn in args:
        try:
            print(summarize(fn, trim))
        except Exception as e:
            print(fn, "ERR", e)
