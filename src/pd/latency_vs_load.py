"""latency_vs_load.py -- latency vs offered load from bench_serving --output-details JSONs (0 SU).
usage: python3 latency_vs_load.py <out prefix> <title> <label>=<dir>/<arm> [...]
For every <dir>/<arm>.r<rate>.json: TTFT p50/p99, TPOT p50/p99 (per-request mean inter-token latency), P99 TBT
(all inter-token gaps), output tok/s. Prints a markdown table and writes <out prefix>.png (3 panels: TTFT, TPOT,
P99 TBT vs rate; p50 solid, p99 dashed)."""
import glob, json, os, re, sys

def pct(v, q):
    v = sorted(v); return v[min(len(v) - 1, int(q * len(v)))] if v else float("nan")

out, title, specs = sys.argv[1], sys.argv[2], sys.argv[3:]
data = {}
for sp in specs:
    lab, path = sp.split("=", 1)
    d, arm = os.path.dirname(path), os.path.basename(path)
    pts = []
    for f in glob.glob(f"{d}/{arm}.r*.json"):
        m = re.match(rf"{re.escape(arm)}\.r([0-9.]+)\.json$", os.path.basename(f))
        if not m:
            continue
        j = json.load(open(f))
        tt = [x * 1e3 for x in j["ttfts"] if x]
        tp = [sum(l) / len(l) * 1e3 for l in j["itls"] if l]
        it = [x * 1e3 for l in j["itls"] for x in l]
        pts.append((float(m.group(1)), pct(tt, .5), pct(tt, .99), pct(tp, .5), pct(tp, .99), pct(it, .99), j.get("output_throughput", 0)))
    data[lab] = sorted(pts)
print(f"### {title}")
print("| arm | rate | TTFT p50 | TTFT p99 | TPOT p50 | TPOT p99 | P99 TBT | out tok/s |")
print("|--|--:|--:|--:|--:|--:|--:|--:|")
for lab, pts in data.items():
    for p in pts:
        print(f"| {lab} | {p[0]:g} | {p[1]:.0f} | {p[2]:.0f} | {p[3]:.1f} | {p[4]:.1f} | {p[5]:.1f} | {p[6]:.0f} |")
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    print("(matplotlib not available: no figure)"); sys.exit(0)
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
for k, (lab, pts) in enumerate(data.items()):
    c = f"C{k}"; r = [p[0] for p in pts]
    ax[0].plot(r, [p[1] for p in pts], "-o", color=c, label=f"{lab} p50"); ax[0].plot(r, [p[2] for p in pts], "--", color=c, label=f"{lab} p99")
    ax[1].plot(r, [p[3] for p in pts], "-o", color=c, label=f"{lab} p50"); ax[1].plot(r, [p[4] for p in pts], "--", color=c, label=f"{lab} p99")
    ax[2].plot(r, [p[5] for p in pts], "-o", color=c, label=lab)
for a_, yl in zip(ax, ("TTFT (ms)", "TPOT (ms)", "P99 TBT (ms)")):
    a_.set_xlabel("offered rate (req/s)"); a_.set_ylabel(yl); a_.grid(alpha=.3)
ax[0].set_yscale("log"); ax[0].legend(fontsize=7); ax[1].legend(fontsize=7); ax[2].legend(fontsize=7)
fig.suptitle(title); fig.tight_layout(); fig.savefig(out + ".png", dpi=130)
print(f"(figure: {out}.png)")
