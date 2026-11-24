# x3_an.py -- X3 tables from x3bw output: per-SM in-flight binding (ldg/tma/lgsts sweeps, L2 vs DRAM, latency) and
# effective DRAM bandwidth vs SM count for each work-around (curves). usage: python3 x3_an.py <x3 dir> [peak_gbps]
import csv, os, sys, glob, collections, statistics
d = sys.argv[1]
R = list(csv.DictReader(open(os.path.join(d, "x3.csv")))) if os.path.exists(os.path.join(d, "x3.csv")) else []
for r in R:
    r["nsm"] = int(r["nsm"]); r["gbps"] = float(r["gbps"]); r["us"] = float(r["us"]); r["x1"] = float(r["x1"]); r["x2"] = float(r["x2"])
by = collections.defaultdict(list)
for r in R: by[r["exp"]].append(r)
P = lambda *a: print(*a)

P("## latency (pointer chase, 1 thread)")
for r in by["lat"]: P(f"- {r['mode']}: {r['x1']:.0f} ns/hop ({r['x2']:.0f} cycles)")

curve = by["curve"]
peak = float(sys.argv[2]) if len(sys.argv) > 2 else max([r["gbps"] for r in curve if r["kind"] in ("ldg", "tma")] or [1])
P(f"\npeak (best plain LDG/TMA in this job): {peak:.0f} GB/s")

P("\n## LDG: GB/s per SM vs in-flight bytes per SM (best over bps/th at equal bytes), W = bytes per thread load")
for mode in ("dram", "l2"):
    for nsm in sorted({r["nsm"] for r in by["ldg"]}):
        rows = [r for r in by["ldg"] if r["mode"] == mode and r["nsm"] == nsm and "_h256" not in r["cfg"]]
        if not rows: continue
        T = sorted({int(r["x1"]) for r in rows})
        P(f"\n{mode} nsm={nsm}: in-flight KB/SM -> GB/s/SM for W=4 | 8 | 16")
        P("| KB/SM | W4 | W8 | W16 |"); P("|--:|--:|--:|--:|")
        for t in T:
            cells = []
            for W in (4, 8, 16):
                v = [r["gbps"] / nsm for r in rows if int(r["x1"]) == t and r["cfg"].startswith(f"W{W}_")]
                cells.append(f"{max(v):.0f}" if v else "")
            P(f"| {t//1024} | " + " | ".join(cells) + " |")
    h = [r for r in by["ldg"] if r["mode"] == mode and "_h256" in r["cfg"]]
    for r in h: P(f"- {mode} nsm={r['nsm']} {r['cfg']}: {r['gbps']/r['nsm']:.0f} GB/s/SM")

P("\n## TMA (minimal consumer): GB/s per SM, rows = in-flight KB/SM, cols = chunk; best over CTAs/SM; [latency ns]")
for mode in ("dram", "l2"):
    for nsm in sorted({r["nsm"] for r in by["tma"]}):
        rows = [r for r in by["tma"] if r["mode"] == mode and r["nsm"] == nsm]
        if not rows: continue
        def parse(c):
            p = dict()
            for x in c.split("_"):
                if x.startswith("T"): p["T"] = int(x[1:-1])
                elif x.startswith("bps"): p["bps"] = int(x[3:])
                elif x.startswith("c"): p["c"] = int(x[1:])
                elif x.startswith("S"): p["S"] = int(x[1:])
            return p
        for r in rows: r.update(parse(r["cfg"]))
        Ts = sorted({r["T"] for r in rows}); Cs = sorted({r["c"] for r in rows})
        P(f"\n{mode} nsm={nsm}")
        P("| KB/SM | " + " | ".join(f"{c//1024}K" for c in Cs) + " |"); P("|--:|" + "--:|" * len(Cs))
        for t in Ts:
            cells = []
            for c in Cs:
                v = [r for r in rows if r["T"] == t and r["c"] == c]
                if v:
                    b = max(v, key=lambda r: r["gbps"]); cells.append(f"{b['gbps']/nsm:.0f} [{b['x1']:.0f}]")
                else: cells.append("")
            P(f"| {t} | " + " | ".join(cells) + " |")

if by["lgsts"]:
    P("\n## LDGSTS (cp.async 16 B): GB/s per SM")
    for r in sorted(by["lgsts"], key=lambda r: (r["nsm"], r["x1"])):
        P(f"- nsm={r['nsm']} {r['cfg']} smem/SM={r['x1']/1024:.0f}KB: {r['gbps']/r['nsm']:.0f} GB/s/SM")

P("\n## does it land in L2? read 16 MB on the full GPU right after (us, median of 3)")
g = collections.defaultdict(list)
for r in by["pfsmoke"]: g[r["mode"]].append(r["us"])
for k, v in g.items(): P(f"- {k}: {statistics.median(v):.2f} us")
P("\n## prefetch-only kernels, 1 GB (kernel time; equals transfer time only if prefetch is back-pressured)")
for r in by["pfonly"]: P(f"- {r['kind']} nsm={r['nsm']} {r['cfg']}: {r['us']:.0f} us -> {r['gbps']:.0f} GB/s")
P("\n## copy engine (GB/s = bytes read per second; each byte is also written)")
for r in by["ce"]:
    extra = f", copy end - spinner end = {r['x1']:.1f} ms, copy enqueued at {r['x2']:.1f} ms" if r["mode"] == "under_spin" else ""
    P(f"- {r['mode']} {r['cfg']}: {r['us']/1e3:.2f} ms, {r['gbps']:.0f} GB/s{extra}")

P("\n## curves: effective DRAM read bandwidth vs SM count (best config per point)")
kinds = ["ldg", "tma", "ldg_h256", "ldg_pfline", "tma_pfbulk", "tma_pfdedicated", "ce_ring"]
best = {}
for k in kinds:
    rows = [r for r in curve if r["kind"] == k]
    if not rows: continue
    for r in rows:
        n = int(r["x1"]) if k == "tma_pfdedicated" else r["nsm"]   # dedicated: total SMs (readers + prefetchers)
        key = (k, n)
        if key not in best or r["gbps"] > best[key]["gbps"]: best[key] = r
ns = sorted({n for (_, n) in best})
P("| SMs | " + " | ".join(kinds) + " |"); P("|--:|" + "--:|" * len(kinds))
for n in ns:
    P(f"| {n} | " + " | ".join(f"{best[(k,n)]['gbps']:.0f} ({best[(k,n)]['gbps']/peak*100:.0f}%)" if (k, n) in best else "" for k in kinds) + " |")
P("\nfewest SMs reaching 80% / 90% of peak (dedicated: readers+prefetchers; ce_ring: reader SMs, CE uses none):")
for k in kinds:
    pts = sorted((n, best[(k, n)]["gbps"]) for (kk, n) in best if kk == k)
    f80 = next((n for n, gb in pts if gb >= 0.8 * peak), None); f90 = next((n for n, gb in pts if gb >= 0.9 * peak), None)
    P(f"- {k}: 80% -> {f80}, 90% -> {f90}")
P("\nbest configs:")
for (k, n), r in sorted(best.items()): P(f"- {k} {n}: {r['cfg']} (reader SMs {r['nsm']})")

P("\n## ncu points")
for f in sorted(glob.glob(os.path.join(d, "ncu_*.csv"))):
    rows = list(csv.reader(open(f)))
    hdr = next((i for i, r in enumerate(rows) if r and r[0] == "ID"), None)
    if hdr is None: P(f"- {os.path.basename(f)}: no data"); continue
    h = rows[hdr]; units = rows[hdr + 1]; vals = rows[hdr + 2] if len(rows) > hdr + 2 else []
    kv = {h[i]: (vals[i] if i < len(vals) else "") + " " + units[i] for i in range(len(h)) if "__" in h[i]}
    P(f"\n{os.path.basename(f)}"); [P(f"  {k} = {v}") for k, v in kv.items()]

# ---------------------------------------------------------------- job 2 (x3b.csv): reps, TPC arm, cudaMemcpyBatchAsync
fb = os.path.join(d, "x3b.csv")
if os.path.exists(fb):
    B = list(csv.DictReader(open(fb)))
    for r in B:
        r["nsm"] = int(r["nsm"]); r["gbps"] = float(r["gbps"]); r["us"] = float(r["us"]); r["x1"] = float(r["x1"]); r["x2"] = float(r["x2"])
    reps = [r for r in B if r["exp"] == "reps"]
    if reps:
        # per (kind, nsm, config without _rN): median of reps; best config per (kind, nsm)
        g = collections.defaultdict(list)
        for r in reps:
            n = int(r["x1"]) if r["kind"] == "tma_pfdedicated" else r["nsm"]
            g[(r["kind"], n, r["cfg"].rsplit("_r", 1)[0])].append(r["gbps"])
        med = {k: (statistics.median(v), min(v), max(v)) for k, v in g.items()}
        bestk = {}
        for (k, n, c), m in med.items():
            if (k, n) not in bestk or m[0] > bestk[(k, n)][1][0]: bestk[(k, n)] = (c, m)
        pk = max(m[0] for (k, n), (c, m) in bestk.items() if k in ("ldg", "tma"))
        P(f"\n## reps (median of 3; plain 4 GB, variants 2 GB); peak = {pk:.0f} GB/s (best plain median)")
        ks = ["ldg", "tma", "ldg_h256", "ldg_pfline", "tma_pfbulk", "tma_pfdedicated"]
        ns2 = sorted({n for (k, n) in bestk})
        P("| SMs | " + " | ".join(ks) + " |"); P("|--:|" + "--:|" * len(ks))
        for n in ns2:
            P(f"| {n} | " + " | ".join(f"{bestk[(k,n)][1][0]:.0f} ({bestk[(k,n)][1][0]/pk*100:.0f}%) [{bestk[(k,n)][1][1]:.0f}-{bestk[(k,n)][1][2]:.0f}]" if (k, n) in bestk else "" for k in ks) + " |")
        for k in ks:
            pts = sorted((n, bestk[(k, n)][1][0]) for (kk, n) in bestk if kk == k)
            f80 = next((n for n, gb in pts if gb >= 0.8 * pk), None); f90 = next((n for n, gb in pts if gb >= 0.9 * pk), None)
            P(f"- {k}: 80% -> {f80}, 90% -> {f90}")
    tp = [r for r in B if r["exp"] == "tpc"]
    if tp:
        P("\n## one SM per TPC vs both (ldg_dyn W16 U4, 2 x 1024 thr per SM; median of 3)")
        g = collections.defaultdict(list)
        for r in tp: g[(r["mode"], r["nsm"], r["cfg"].rsplit("_rep", 1)[0])].append(r)
        P("| mode | ctx SMs | SMs used | active SMs | GB/s | GB/s per active SM | max/min bytes per SM |"); P("|--|--:|--|--:|--:|--:|--:|")
        for (m, n, c), v in sorted(g.items()):
            gb = statistics.median([x["gbps"] for x in v]); act = v[0]["x1"]
            P(f"| {m} | {n} | {c} | {act:.0f} | {gb:.0f} | {gb/act:.0f} | {max(x['x2'] for x in v):.2f} |")
    cb = [r for r in B if r["exp"] == "ceb"]
    if cb:
        P("\n## cudaMemcpyBatchAsync (512 MB D2D)")
        for r in cb:
            P(f"- {r['mode']} {r['cfg']}: {r['us']/1e3:.2f} ms, {r['gbps']:.0f} GB/s" + (f", copy end - spinner end {r['x1']:.2f} ms" if r["mode"] == "under_spin" else ""))
pl = os.path.join(d, "x3p.log")
if os.path.exists(pl):
    P("\n## side task: phases sustained (layer = qkv + attn + o + MoE)")
    for l in open(pl):
        if l.startswith("phase,") or l.startswith("green"): P("- " + l.strip())
pn = os.path.join(d, "x3pncu.csv")
if os.path.exists(pn):
    rows = list(csv.reader(open(pn)))
    h = next((i for i, r in enumerate(rows) if r and r[0] == "ID"), None)
    if h is not None:
        H = rows[h]; data = rows[h + 2:]
        ix = {k: H.index(k) for k in H}
        agg = collections.defaultdict(lambda: collections.defaultdict(float))
        for r in data:
            if len(r) != len(H): continue
            import re
            mm = next((re.search(r"((?:dec|pre)_\w+\|\d+)", x) for x in r[:8] if re.search(r"(?:dec|pre)_\w+\|\d+", x)), None)
            lab = mm.group(1) if mm else "?"
            t = float(r[ix["gpu__time_duration.sum"]].replace(",", "")) / 1e3
            a = agg[lab]; a["t"] += t
            for k in ("sm__throughput.avg.pct_of_peak_sustained_elapsed", "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed", "dram__throughput.avg.pct_of_peak_sustained_elapsed"):
                a[k] += t * float(r[ix[k]].replace(",", ""))
            a["dramB"] += float(r[ix["dram__bytes_read.sum"]].replace(",", ""))
        P("\n## side task ncu (time-weighted over the kernels of each part; % of the WHOLE GPU's peak)")
        P("| part|SMs | us | SM throughput % | tensor pipe % | DRAM % | DRAM GB read |"); P("|--|--:|--:|--:|--:|--:|")
        for lab, a in sorted(agg.items()):
            t = a["t"]
            P(f"| {lab} | {t:.1f} | {a['sm__throughput.avg.pct_of_peak_sustained_elapsed']/t:.1f} | {a['sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed']/t:.1f} | {a['dram__throughput.avg.pct_of_peak_sustained_elapsed']/t:.1f} | {a['dramB']/1e9:.3f} |")
