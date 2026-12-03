"""yld_mp_an.py -- tables for yld_mp.py (memory-affinity partitions). usage: python yld_mp_an.py DIR
Q1: chunk-color recovery (mp_q1.json). Q2: victim GB/s alone per partition (median over reps). Q3: GB/s on/alone per victim x load
(= t_alone / t_on, same rep, same partition), raw and /spin (t ratio divided by the spin victim's t ratio under that load and rep),
plus the load's own GB/s in that arm (from its burst time) next to its alone GB/s (victim none). Q4: the pre-registered decision.
"""
import json, statistics, sys, collections
D = sys.argv[1].rstrip("/")
q1 = json.load(open(D + "/mp_q1.json"))
R = [json.loads(l) for l in open(D + "/ymp.jsonl") if l.strip()]
def med(x):
    x = [v for v in x if v is not None]
    return statistics.median(x) if x else None
def f(v, n=3): return "-" if v is None else (f"{v:.{n}f}" if isinstance(v, float) else str(v))
print("## Q1")
for k in ("SMA", "SMB", "t_passA_s", "consistent", "n_side0", "n_side1", "pages", "page_frac0_median", "page_frac0_p1_p99",
          "pages_within_0p45_0p55", "mask_low_bits12_20", "page_pattern_linear_match_median", "pages_pattern_linear_ge_0p99", "color0_frac",
          "base_mod_2MB"):
    print(f"  {k}: {q1.get(k)}")
for w in ("A", "B"):
    c = q1[w]
    print(f"  SM {w}: thr {c['thr']:.0f} cyc, near med {c['near_med']} (p5-p95 {c['near_p5_p95']}), far med {c['far_med']} (p5-p95 {c['far_p5_p95']}), "
          f"gap {c['gap']:.0f}, near frac {c['near_frac']:.3f}, ambiguous {c['ambiguous_frac']:.4f}")
side = q1["sm_side"]; gap = q1["sm_gap"]
s0 = sorted(int(s) for s, v in side.items() if v == 0); s1 = sorted(int(s) for s, v in side.items() if v == 1)
print(f"  side 0 (A's) smids: {s0}\n  side 1 smids: {s1}")
print(f"  |gap| range same side {min(abs(gap[str(s)]) for s in s0):.0f}-{max(abs(gap[str(s)]) for s in s0):.0f}, "
      f"other side {min(abs(gap[str(s)]) for s in s1):.0f}-{max(abs(gap[str(s)]) for s in s1):.0f} cycles" if s0 and s1 else "")
parts = [r for r in R if r.get("kind") == "partition"]
cal = {r["part"]: r for r in R if r.get("kind") == "loadcal"}
arms = [r for r in R if r.get("kind") == "arm"]
dec = {}
for P in parts:
    pn = P["part"]
    print(f"\n## partition {pn}: side {P['side']}, decode groups {P['groups_decode']}, ND {P['ND']} ({P['decode_on_side']} on side, pure {P['pure']}), "
          f"NP {P['NP']} (far side {P['prefill_on_far_side']}, near side {P['prefill_on_near_side']})")
    c = cal.get(pn, {})
    print(f"  load calibration: lo {c.get('lo')} hi {c.get('hi')} pstr {c.get('pstr')}; alone GB/s per load (eager): {c.get('alone_GBs')}")
    A = [r for r in arms if r["part"] == pn]
    alone = {(r["victim"], r["rep"]): r for r in A if r["load"] == "none" and r["victim"] != "none"}
    lalone = collections.defaultdict(list)
    for r in A:
        if r["victim"] == "none" and r["load"] != "none": lalone[r["load"]].append(r.get("load_GBs_in_arm"))
    print("\n  Q2 alone (median over reps):")
    print("  | victim | GB/s alone | / vI | t_alone us | MHz (clk) |")
    print("  |--|--:|--:|--:|--:|")
    gb = {}
    for v in dict.fromkeys(r["victim"] for r in A if r["victim"] != "none"):
        rs = [r for (vv, _), r in alone.items() if vv == v]
        gb[v] = med([r.get("GBs_all") for r in rs])
    for v in dict.fromkeys(r["victim"] for r in A if r["victim"] != "none"):
        rs = [r for (vv, _), r in alone.items() if vv == v]
        print(f"  | {v} | {f(gb[v], 0)} | {f(gb[v] / gb['vI']) if gb.get(v) and gb.get('vI') else '-'} | {f(med([r.get('us_all') for r in rs]), 1)} | "
              f"{f(med([r.get('MHz_all') for r in rs]), 0)} |")
    spin = {}
    for r in A:
        if r["victim"] == "spin" and r["load"] != "none" and ("spin", r["rep"]) in alone and r.get("us_on"):
            spin[(r["load"], r["rep"])] = r["us_on"] / alone[("spin", r["rep"])]["us_all"]
    loads = [l for l in ("lo_pI", "lo_pN", "lo_pF", "lo_pFo", "lo_pstr", "hi_pI", "hi_pN", "hi_pF", "hi_pFo") if any(r["load"] == l for r in A)]
    cell = collections.defaultdict(list)
    for r in A:
        if r["victim"] in ("none",) or r["load"] == "none": continue
        a_ = alone.get((r["victim"], r["rep"]))
        if not a_ or not r.get("us_on"): continue
        tr = r["us_on"] / a_["us_all"]; sr = spin.get((r["load"], r["rep"]))
        cell[(r["victim"], r["load"])].append(dict(raw=1 / tr, norm=(sr / tr) if sr else None, tr=tr, mhz=r.get("MHz_on"), lg=r.get("load_GBs_in_arm"),
                                                   off=(r["us_off"] / a_["us_all"]) if r.get("us_off") else None, non=r.get("n_on"), cap=r.get("cap")))
    print("\n  Q3 victim GB/s on/alone, raw (/spin); spin & clk rows: time on/alone and in-burst MHz; last row: load GB/s in arm with victim vN / alone")
    print("  | victim | " + " | ".join(loads) + " |")
    print("  |--|" + "--:|" * len(loads))
    for v in ("spin", "clk", "a8x4", "vI", "vN", "vF", "vI_m", "vN_m", "vF_m"):
        row = []
        for l in loads:
            cc = cell.get((v, l))
            if not cc: row.append("-"); continue
            if v == "spin": row.append(f"{med([x['tr'] for x in cc]):.3f}")
            elif v == "clk": row.append(f"{med([x['mhz'] for x in cc]) or 0:.0f} MHz")
            else: row.append(f"{med([x['raw'] for x in cc]):.3f} ({f(med([x['norm'] for x in cc]))})")
        if any(x != "-" for x in row): print(f"  | {v} | " + " | ".join(row) + " |")
    row = []
    for l in loads:
        cc = cell.get(("vN", l)); la = med(lalone.get(l, []))
        row.append(f"{f(med([x['lg'] for x in cc]) if cc else None, 0)} / {f(la, 0)}")
    print("  | load GB/s (w/ vN / alone) | " + " | ".join(row) + " |")
    print("\n  per-rep raw (spread), off/alone, n_on, cap:")
    for (v, l), cc in sorted(cell.items()):
        if v in ("spin", "clk"): continue
        print(f"    {v}|{l}: raw " + " ".join(f(x["raw"]) for x in cc) + " off " + " ".join(f(x["off"]) for x in cc) +
              f" n_on {[x['non'] for x in cc]} cap {any(x['cap'] for x in cc)}")
    def g(v, l, k="raw"):
        cc = cell.get((v, l)); return med([x[k] for x in cc]) if cc else None
    dec[pn] = dict(single_loss_near=(1 - gb["vN"] / gb["vI"]) if gb.get("vN") and gb.get("vI") else None,
                   single_loss_far=(1 - gb["vF"] / gb["vI"]) if gb.get("vF") and gb.get("vI") else None,
                   shared_loss={lv: (1 - g("vI", f"{lv}_pI")) if g("vI", f"{lv}_pI") else None for lv in ("lo", "hi")},
                   separated={lv: dict(vN_pF=g("vN", f"{lv}_pF"), vN_pF_norm=g("vN", f"{lv}_pF", "norm"), vN_pFo=g("vN", f"{lv}_pFo"),
                                       vN_pFo_norm=g("vN", f"{lv}_pFo", "norm"), vN_pN=g("vN", f"{lv}_pN"), vI_pI=g("vI", f"{lv}_pI"))
                              for lv in ("lo", "hi")},
                   pure=P["pure"])
print("\n## Q4 decision inputs (pre-registered: main = P0, lo level primary; /spin for the >= 0.97 test)")
for pn, d in dec.items():
    print(f"  {pn}: {json.dumps(d)}")
