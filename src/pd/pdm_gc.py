# pdm_gc.py -- A1 prerequisite: attention replay with decode / prefill on green-context SM partitions (pdm.py --vp-mode gc)
# usage: python3 pdm_gc.py <dir with gc.jsonl, gc_grid.jsonl>
import json, collections, statistics, sys, os
d = sys.argv[1]
g = collections.defaultdict(list)
for l in open(os.path.join(d, "gc.jsonl")):
    r = json.loads(l)
    if r["qa_ok"]:
        g[(r["kind"], r["bs"], r["c"], r["n"], str(r["split"]))].append(r)
med = lambda k, f: statistics.median([f(r) for r in g[k]]) if g.get(k) else float("nan")
rng = lambda k, f: (min(f(r) for r in g[k]), max(f(r) for r in g[k])) if g.get(k) else (float("nan"),) * 2
bss = sorted({k[1] for k in g if k[1] is not None}); pc = sorted({(k[2], k[3]) for k in g if k[2] is not None})
sp = ["4", "6", "8"]; sms = {"4": 32, "6": 48, "8": 64}
print("### alone (48 layers, ms)")
print("| | full GPU | decode on 32 / 48 / 64 SM | prefill on 100 / 84 / 68 SM |")
print("|--|--:|--|--|")
for bs in bss:
    print(f"| D bs={bs} | {med(('D',bs,None,None,'full'), lambda r: r['d']):.2f} | " +
          " / ".join(f"{med(('D',bs,None,None,s), lambda r: r['d']):.2f}" for s in sp) + " | |")
for c, n in pc:
    print(f"| P c={c} n={n} | {med(('P',None,c,n,'full'), lambda r: r['p']):.2f} | | " +
          " / ".join(f"{med(('P',None,c,n,s), lambda r: r['p']):.2f}" for s in sp) + " |")
print("\n### concurrent (layer-synchronous). full = whole GPU, decode stream priority high; gcK = decode on K SMs, prefill on the rest")
print("| bs | c | n | D+P alone (full) | span full | span gc32 / gc48 / gc64 | best saving vs D+P | D in concurrent: full / gc32 / gc48 / gc64 (D alone full) |")
print("|--:|--:|--:|--:|--:|--|--:|--|")
for bs in bss:
    da = med(("D", bs, None, None, "full"), lambda r: r["d"])
    for c, n in pc:
        pa = med(("P", None, c, n, "full"), lambda r: r["p"])
        sf = med(("C", bs, c, n, "full"), lambda r: r["span"])
        sg = {s: med(("C", bs, c, n, s), lambda r: r["span"]) for s in sp}
        best = min([sf] + list(sg.values()))
        dc = [med(("C", bs, c, n, x), lambda r: r["d"]) for x in ["full"] + sp]
        print(f"| {bs} | {c} | {n} | {da+pa:.2f} | {sf:.2f} | " + " / ".join(f"{sg[s]:.2f}" for s in sp) +
              f" | {(da+pa-best):+.2f} ({(da+pa-best)/(da+pa)*100:+.0f}%) | " + " / ".join(f"{x:.2f}" for x in dc) + f" ({da:.2f}) |")
spread = [max(rng(k, lambda r: r["span"])) / min(rng(k, lambda r: r["span"])) - 1 for k in g if g[k] and min(rng(k, lambda r: r["span"])) > 0]
print(f"\nrep spread of span (max/min − 1): median {statistics.median(spread)*100:.1f}%, max {max(spread)*100:.1f}%")
gp = os.path.join(d, "gc_grid.jsonl")
if os.path.exists(gp):
    print("\n### FA3 grid on green-context streams (layer 0)")
    for l in open(gp):
        r = json.loads(l)
        ks = [k for k in r["kernels"] if "FlashAttnFwdSm90" in k["name"] or "enable_sm90" in k["name"]]
        print(f"- {r['variant']}: " + "; ".join(f"grid {k['grid']} {k['us']:.1f} us" for k in ks))
