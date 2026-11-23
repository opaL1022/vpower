# pdm_m4.py -- M4: aggregate ncu raw CSV (pdm.py --vp-mode m4 under ncu --nvtx) per module and kernel; GEMM weight-read multiples.
# usage: python3 pdm_m4.py <dir with ncu.log and m4/m4_experts.jsonl>
# ncu default --clock-control base: kernel durations are at base clock (use them for shares, not absolute ms); DRAM bytes
# are with --cache-control all (L2 flushed before each kernel) -> upper bound of per-kernel HBM traffic.
import csv, collections, re, json, statistics, sys, os
d = sys.argv[1]
rows = list(csv.reader(open(os.path.join(d, "ncu.log"))))
hi = next(i for i, r in enumerate(rows) if "Kernel Name" in r)
H = rows[hi]; D = [r for r in rows[hi + 2:] if len(r) == len(H)]
ix = {h: i for i, h in enumerate(H)}
nv = next(i for i, h in enumerate(H) if h.startswith("thread Domain"))
f = lambda r, k: float(r[ix[k]].replace(",", ""))
NL = 48
def short(n):
    n = re.sub(r"^void ", "", n); n = re.sub(r"<.*", "", n); n = re.sub(r"\(.*", "", n); return n[:60]
def mod(r):
    m = re.findall(r":L(\d+):(\w+):", r[nv]); k = m[-1][1] if m else "outside"
    return ("mlp:" + k) if k in ("gate", "experts", "mlp") else ("layer-other" if k == "layer" else k)
agg = collections.defaultdict(lambda: [0, 0.0, 0.0, 0.0]); mods = collections.defaultdict(lambda: [0, 0.0, 0.0, 0.0])
for r in D:
    for a in (agg[(mod(r), short(r[ix["Kernel Name"]]))], mods[mod(r)]):
        a[0] += 1; a[1] += f(r, "dram__bytes_read.sum"); a[2] += f(r, "dram__bytes_write.sum"); a[3] += f(r, "gpu__time_duration.sum")
T = sum(a[3] for a in mods.values())
print(f"kernels {len(D)}, kernel time sum {T/1e6:.2f} ms (base clock), DRAM read {sum(a[1] for a in mods.values())/1e9:.2f} GB, write {sum(a[2] for a in mods.values())/1e9:.2f} GB\n")
print("| module | kernels | DRAM read MB/layer | DRAM write MB/layer | time µs/layer (base clk) | time share | read BW GB/s |")
print("|--|--:|--:|--:|--:|--:|--:|")
for m, b in sorted(mods.items(), key=lambda x: -x[1][3]):
    print(f"| {m} | {b[0]} | {b[1]/NL/1e6:.2f} | {b[2]/NL/1e6:.2f} | {b[3]/NL/1e3:.1f} | {b[3]/T*100:.1f}% | {b[1]/b[3]:.0f} |")
print("\n| module | kernel | count | read MB/layer | write MB/layer | µs/layer | share |")
print("|--|--|--:|--:|--:|--:|--:|")
for (m, k), a in sorted(agg.items(), key=lambda x: -x[1][3])[:12]:
    print(f"| {m} | `{k}` | {a[0]} | {a[1]/NL/1e6:.2f} | {a[2]/NL/1e6:.2f} | {a[3]/NL/1e3:.1f} | {a[3]/T*100:.1f}% |")
ex = json.loads(open(os.path.join(d, "m4", "m4_experts.jsonl")).read())["per_layer"]
act = [x[1] for x in ex]
print(f"\nactive experts per layer (2048-token prefill): mean {statistics.mean(act):.1f}, min {min(act)}, max {max(act)} of 128")
per = collections.defaultdict(list)
for r in D:
    if "fused_moe_kernel" in r[ix["Kernel Name"]]:
        per[int(re.findall(r":L(\d+):", r[nv])[0])].append(f(r, "dram__bytes_read.sum"))
w13, w2 = 1536 * 2048, 2048 * 768
r13 = [v[0] / (ex[L][1] * w13) for L, v in per.items()]; r2 = [v[1] / (ex[L][1] * w2) for L, v in per.items()]
print(f"MoE w13 GEMM DRAM read / (active experts x w13 bytes): median {statistics.median(r13):.2f} [{min(r13):.2f}-{max(r13):.2f}] (includes gathered activations)")
print(f"MoE w2  GEMM DRAM read / (active experts x w2 bytes):  median {statistics.median(r2):.2f} [{min(r2):.2f}-{max(r2):.2f}]")
for key, wb, a in (("qkv", 10485760, 2048 * 2048), ("o", 8388608, 2048 * 4096)):
    v = [f(r, "dram__bytes_read.sum") for r in D if re.findall(r":L\d+:%s:" % key, r[nv]) and "deep_gemm" in r[ix["Kernel Name"]]]
    print(f"{key} GEMM: DRAM read median {statistics.median(v)/1e6:.2f} MB; weight {wb/1e6:.2f} MB; fp8 activation {a/1e6:.2f} MB; (read - activation)/weight = {(statistics.median(v)-a)/wb:.2f}")
