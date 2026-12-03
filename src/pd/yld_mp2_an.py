"""yld_mp2_an.py -- tables + pre-registered decision for yld_mp2.py (asymmetric coloring: pressurer confined to one color,
victim interleaved). usage: python yld_mp2_an.py DIR
Victim ratio = GB/s on/alone = t_alone / t_on (same rep), raw and /spin (divided by spin's t ratio under that load and rep).
Load GB/s alone = victim-none arms (from burst time); load GB/s in arm = from the burst time in that victim's arm.
Decision (pre-registered in pd/MEASURE.md): per level, R_sh = vI|p050 raw, R_f = vI|p{f} raw;
  improvement(f) = (R_f - R_sh) / (1 - R_sh)   (no verdict at a level if 1 - R_sh < 0.02);
  load drop(f) = 1 - alone GB/s(p{f}) / alone GB/s(p050);  in-arm guard(f) = load GB/s in vI arm (p{f}) / (p050) >= 0.95.
  PASS(level) = improvement(0) >= 0.5 and load drop(0) <= 0.05 and guard(0). Primary level = lo (~1.1 TB/s).
"""
import json, statistics, sys, collections
D = sys.argv[1].rstrip("/")
R = [json.loads(l) for l in open(D + "/ymp.jsonl") if l.strip()]
def med(x):
    x = [v for v in x if v is not None]
    return statistics.median(x) if x else None
def f3(v, n=3): return "-" if v is None else f"{v:.{n}f}"
def f0(v): return "-" if v is None else f"{v:,.0f}"
q1 = json.load(open(D + "/mp_q1.json"))
print(f"## Q1: consistent {q1['consistent']:.4f}, gap A {q1['A']['gap']:.0f} cyc (near {q1['A']['near_med']}, far {q1['A']['far_med']}), "
      f"sides {q1['n_side0']}/{q1['n_side1']}, mask {q1['mask_low_bits12_20']}, pages linear>=0.99 {q1['pages_pattern_linear_ge_0p99']:.3f}")
for r in R:
    if r.get("kind") in ("partition", "tables", "loadcal", "gate"):
        print(f"## {r['kind']}: " + json.dumps({k: v for k, v in r.items() if k not in ('kind', 'decode_smids')}))
arms = [r for r in R if r.get("kind") == "arm" and r["rep"] >= 0]
alone = {(r["victim"], r["rep"]): r for r in arms if r["load"] == "none" and r["victim"] != "none"}
lalone = collections.defaultdict(list)
for r in arms:
    if r["victim"] == "none" and r["load"] != "none": lalone[r["load"]].append(r.get("load_GBs_in_arm"))
print("\n## victim alone (median over reps; per rep)")
for v in ("a8x4", "vI", "spin", "clk"):
    rs = sorted((r for (vv, _), r in alone.items() if vv == v), key=lambda r: r["rep"])
    if v == "clk": print(f"  clk: MHz {f0(med([r.get('MHz_all') for r in rs]))}")
    elif v == "spin": print(f"  spin: us {f3(med([r.get('us_all') for r in rs]), 1)}")
    else: print(f"  {v}: {f0(med([r.get('GBs_all') for r in rs]))} GB/s  (" + ", ".join(f0(r.get('GBs_all')) for r in rs) + ")")
spin = {}
for r in arms:
    if r["victim"] == "spin" and r["load"] != "none" and ("spin", r["rep"]) in alone and r.get("us_on"):
        spin[(r["load"], r["rep"])] = r["us_on"] / alone[("spin", r["rep"])]["us_all"]
cell = collections.defaultdict(list)
for r in arms:
    if r["victim"] == "none" or r["load"] == "none": continue
    a_ = alone.get((r["victim"], r["rep"]))
    if not a_ or not r.get("us_on"): continue
    tr = r["us_on"] / a_["us_all"]; sr = spin.get((r["load"], r["rep"]))
    cell[(r["victim"], r["load"])].append(dict(raw=1 / tr, norm=(sr / tr) if sr else None, tr=tr, mhz=r.get("MHz_on"), lg=r.get("load_GBs_in_arm"),
                                               off=(r["us_off"] / a_["us_all"]) if r.get("us_off") else None, non=r.get("n_on"), cap=r.get("cap"),
                                               mn=r.get("smi_MHz_min"), rs=r.get("reasons")))
def g(v, l, k="raw"):
    cc = cell.get((v, l)); return med([x[k] for x in cc]) if cc else None
TN = ["p000", "p025", "p050", "p100", "pI"]
for lv in ("lo", "hi"):
    loads = [f"{lv}_{t}" for t in TN]
    print(f"\n## level {lv}: victim GB/s on/alone raw (/spin); spin = time on/alone; clk = in-burst MHz")
    print("| victim | " + " | ".join(loads) + " |"); print("|--|" + "--:|" * len(loads))
    for v in ("spin", "clk", "vI", "a8x4"):
        row = []
        for l in loads:
            cc = cell.get((v, l))
            if not cc: row.append("-")
            elif v == "spin": row.append(f3(med([x["tr"] for x in cc])))
            elif v == "clk": row.append(f0(med([x["mhz"] for x in cc])))
            else: row.append(f"{f3(med([x['raw'] for x in cc]))} ({f3(med([x['norm'] for x in cc]))})")
        print(f"| {v} | " + " | ".join(row) + " |")
    print("| load GB/s alone | " + " | ".join(f0(med(lalone.get(l, []))) for l in loads) + " |")
    for v in ("vI", "a8x4", "spin"):
        print(f"| load GB/s in {v} arm | " + " | ".join(f0(g(v, l, "lg")) for l in loads) + " |")
print("\n## per-rep raw (spread), off/alone, n_on, 0x4 cap, smi min MHz, reasons")
for (v, l), cc in sorted(cell.items()):
    if v == "clk": continue
    print(f"  {v}|{l}: raw " + " ".join(f3(x["raw"]) for x in cc) + " off " + " ".join(f3(x["off"]) for x in cc) +
          f" n_on {[x['non'] for x in cc]} cap {any(x['cap'] for x in cc)} smi_min {min((x['mn'] for x in cc if x['mn']), default=None)} "
          f"reasons {sorted(set(x['rs'] for x in cc if x['rs']))}")
print("\n## decision (pre-registered; primary level lo, raw decides, /spin shown)")
for lv in ("lo", "hi"):
    sh = g("vI", f"{lv}_p050"); shn = g("vI", f"{lv}_p050", "norm")
    la = {t: med(lalone.get(f"{lv}_{t}", [])) for t in TN}
    out = dict(level=lv, R_shared=sh, R_shared_norm=shn)
    for t in ("p000", "p025", "p100", "pI"):
        rf = g("vI", f"{lv}_{t}"); rfn = g("vI", f"{lv}_{t}", "norm")
        imp = (rf - sh) / (1 - sh) if (rf is not None and sh is not None and 1 - sh >= 0.02) else None
        impn = (rfn - shn) / (1 - shn) if (rfn is not None and shn is not None and 1 - shn >= 0.02) else None
        drop = (1 - la[t] / la["p050"]) if la.get(t) and la.get("p050") else None
        lg_f, lg_s = g("vI", f"{lv}_{t}", "lg"), g("vI", f"{lv}_p050", "lg")
        guard = (lg_f / lg_s) if lg_f and lg_s else None
        out[t] = dict(R=rf, R_norm=rfn, improvement=imp, improvement_norm=impn, load_alone=la.get(t), load_drop=drop, inarm_ratio=guard)
    p = out["p000"]
    if sh is None or 1 - sh < 0.02: verdict = "no verdict (1 - R_shared < 0.02: nothing to improve)"
    else:
        ok = (p["improvement"] is not None and p["improvement"] >= 0.5 and p["load_drop"] is not None and p["load_drop"] <= 0.05
              and p["inarm_ratio"] is not None and p["inarm_ratio"] >= 0.95)
        verdict = "PASS" if ok else "FAIL"
    out["verdict_f0"] = verdict
    def rnd(x): return round(x, 4) if isinstance(x, float) else ({k: rnd(v) for k, v in x.items()} if isinstance(x, dict) else x)
    print(json.dumps(rnd(out), indent=1))
