"""share_curve.py -- prefill-share knob sweep at one rate: TTFT p50/p90, TPOT p50, P99 TBT (= P99 ITL over all
tokens) per arm, from <dir>/<arm>.r<rate>.json (bench_serving --output-details).
usage: python3 share_curve.py <rate> <dir> [<dir> ...]
All directories go into one table (e.g. the GPUs of one pack job); ratios are to the mixed4096 arm among them (same job, same node)."""
import json, sys, glob, os

def pct(v, q):
    v = sorted(v); return v[min(len(v) - 1, int(q * len(v)))] if v else float("nan")

rate = sys.argv[1]
if True:
    rows = []
    d = " ".join(sys.argv[2:])
    for f in sorted(sum((glob.glob(f"{x}/*.r{rate}.json") for x in sys.argv[2:]), [])):
        arm = os.path.basename(f)[: -len(f".r{rate}.json")]
        j = json.load(open(f))
        tt = [x * 1e3 for x in j["ttfts"] if x]
        itl = [x * 1e3 for l in j["itls"] for x in l]
        tpot = [ (sum(l) / len(l)) * 1e3 for l in j["itls"] if l]
        rows.append((arm, pct(tt, .5), pct(tt, .9), pct(tpot, .5), pct(itl, .99), j.get("output_throughput", 0)))
    mx = [r for r in rows if r[0].startswith("mixed")]
    print(f"== {d}")
    print("| arm | TTFT p50 | TTFT p90 | TPOT p50 | P99 TBT | tok/s | TTFT p50 / mixed | P99 TBT / mixed |")
    print("|--|--:|--:|--:|--:|--:|--:|--:|")
    for r in rows:
        rt = f"{r[1] / mx[0][1]:.2f}" if mx else "—"; rb = f"{r[4] / mx[0][4]:.2f}" if mx else "—"
        print(f"| {r[0]} | {r[1]:.0f} | {r[2]:.0f} | {r[3]:.2f} | {r[4]:.1f} | {r[5]:.0f} | {rt} | {rb} |")
