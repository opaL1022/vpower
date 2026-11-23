# pdm_gc2.py -- partition-aware launch sizing on green contexts (pdm.py --vp-mode gc2)
# usage: python3 pdm_gc2.py <dir with gc2.jsonl, gc2_grid.jsonl>
import json, collections, statistics, sys, os
d = sys.argv[1]
g = collections.defaultdict(list)
for l in open(os.path.join(d, "gc2.jsonl")):
    r = json.loads(l)
    if r["qa_ok"]:
        g[(r["kind"], r["bs"], tuple(r["work"]) if r["work"] else None, r["split"], r["limit"])].append(r)
m = lambda k, f: statistics.median([f(r) for r in g[k]]) if g.get(k) else float("nan")
splits = [s for s in ("4", "6", "8") if any(k[3] == s for k in g)]
sms = {"4": (32, 100), "6": (48, 84), "8": (64, 68), "full": (132, 132)}
works = sorted({k[2] for k in g if k[2]})
bss = sorted({k[1] for k in g if k[1]})
print("### grids actually launched on the prefill partition (layer 0, profiler)")
gp = os.path.join(d, "gc2_grid.jsonl")
if os.path.exists(gp):
    for l in open(gp):
        r = json.loads(l)
        ks = "; ".join(f"grid {k['grid'][0]}" for k in r["kernels"] if k["grid"] and k["grid"][0] > 1)
        print(f"- split {r['split']} (prefill {r['prefill_sms']} SM), {r['work'][0]} {r['work'][1]}, limit {r['limit']}: {ks}")
print("\n### prefill-side work alone (48 layers, ms): unlimited grid -> grid limited to the partition")
print("| work | full GPU | " + " | ".join(f"prefill {sms[s][1]} SM: unlim → lim" for s in splits) + " |")
print("|--|--:|" + "--|" * len(splits))
for w in works:
    row = [f"{m(('P', None, w, 'full', None), lambda r: r['p']):.2f}"]
    for s in splits:
        a, b = m(("P", None, w, s, None), lambda r: r["p"]), m(("P", None, w, s, "part"), lambda r: r["p"])
        row.append(f"{a:.2f} → {b:.2f} ({(b/a-1)*100:+.0f}%)")
    print(f"| {w[0]} {w[1]} | " + " | ".join(row) + " |")
print("\n### concurrent, layer-synchronous: span and decode attention (ms). D alone on the decode partition in [ ]")
print("| bs | work | full: span / D | " + " | ".join(f"gc{sms[s][0]}: span unlim → lim / D unlim → lim [D alone]" for s in splits) + " |")
print("|--:|--|--|" + "--|" * len(splits))
for bs in bss:
    for w in works:
        row = [f"{m(('C', bs, w, 'full', None), lambda r: r['span']):.2f} / {m(('C', bs, w, 'full', None), lambda r: r['d']):.2f}"]
        for s in splits:
            su, sl = m(("C", bs, w, s, None), lambda r: r["span"]), m(("C", bs, w, s, "part"), lambda r: r["span"])
            du, dl = m(("C", bs, w, s, None), lambda r: r["d"]), m(("C", bs, w, s, "part"), lambda r: r["d"])
            da = m(("D", bs, None, s, None), lambda r: r["d"])
            row.append(f"{su:.2f} → {sl:.2f} / {du:.2f} → {dl:.2f} [{da:.2f}]")
        print(f"| {bs} | {w[0]} {w[1]} | " + " | ".join(row) + " |")
print("\nD alone, full GPU: " + ", ".join(f"bs={bs} {m(('D', bs, None, 'full', None), lambda r: r['d']):.2f}" for bs in bss))
