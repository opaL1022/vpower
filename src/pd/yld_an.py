"""yld_an.py -- tables for MEASURE "有界讓路與逐 phase L2 策略可行性 microbench".
usage: python yld_an.py DIR_yk1 [DIR_yk2]
  direction 1 (yb_Y.jsonl, yb_NP.jsonl): per (prefill c:n, decode bs:ctx) and arm, the median over reps of
    decode attention latency p50 / p90 / p99 (us), slow share (lat > 2 x solo p50 of the same decode config), reaction
    p50 / p99 (us), prefill time per call (us, span / calls) relative to solo stock m0 of the same process; plus the
    range over reps of p99 and prefill.
  direction 2 (yl2.jsonl): prefill per-call us, stretch vs prefill alone (same policy), clock-normalised stretch,
    decode-load GB/s.
"""
import json, os, statistics, sys
from collections import defaultdict

def load(p):
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []
def med(xs): return statistics.median(xs) if xs else float("nan")
def rng(xs): return (max(xs) - min(xs)) if xs else float("nan")

d1 = sys.argv[1]
for kind in ("Y", "NP"):
    rows = load(os.path.join(d1, f"yb_{kind}.jsonl"))
    if not rows: continue
    print(f"\n### process {kind}: {len(rows)} arms")
    solo_d = defaultdict(list); solo_p = defaultdict(list)
    for r in rows:
        if r["label"].startswith("solo_D"): solo_d[(r["label"], tuple(r["dc"]))].append(r)
        if r["label"].startswith("solo_P"): solo_p[(r["label"], tuple(r["pc"]))].append(r)
    print("\nsolo decode (us): label, bs:ctx, lat p50 / p99 (median over reps), p50 range")
    for (lab, dc), rs in sorted(solo_d.items()):
        print(f"| {lab} | {dc[0]}:{dc[1]} | {med([r['lat_p50'] for r in rs]):.1f} | {med([r['lat_p99'] for r in rs]):.1f} | {rng([r['lat_p50'] for r in rs]):.1f} |")
    print("\nsolo prefill (us per call, span/calls; p50 of event duration; gap p50; MHz)")
    for (lab, pc), rs in sorted(solo_p.items(), key=lambda x: (x[0][1], x[0][0])):
        print(f"| {lab} | {pc[0]}:{pc[1]} | {med([r['pre_span_per_call'] for r in rs]):.1f} | {med([r['pre_call_p50'] for r in rs]):.1f} | "
              f"{med([r['pre_gap_p50'] for r in rs]):.1f} | {rng([r['pre_span_per_call'] for r in rs]):.1f} | {med([r['sm_MHz'] for r in rs]):.0f} | bad {sum(r['n_bad'] for r in rs)}/{sum(r['n_checked'] for r in rs)} |")
    pd_ = defaultdict(list)
    for r in rows:
        if r["label"].startswith("PD_"): pd_[(tuple(r["pc"]), tuple(r["dc"]), r["label"])].append(r)
    print("\nconcurrent: c:n | bs:ctx | arm | lat p50 | p90 | p99 (range) | p99/solo p50 | slow% | react p50 | react p99 | prefill us/call | vs solo stock m0 | gap p50 | MHz | W | yield exits/call | bad")
    for (pc, dc, lab), rs in sorted(pd_.items()):
        gk = rs[0].get("gck", 0)
        sd = solo_d.get(("solo_D", dc)); s0 = med([r["lat_p50"] for r in sd]) if sd else float("nan")
        sp0 = solo_p.get(("solo_P_stock0", pc)); p0 = med([r["pre_span_per_call"] for r in sp0]) if sp0 else float("nan")
        slow = [100.0 * sum(1 for v in r["lat_raw"] if v > 2 * s0) / len(r["lat_raw"]) for r in rs]
        ex = [r.get("yield_exits", 0) / max(1, r["n_pre"]) for r in rs] if "yield_exits" in rs[0] else None
        print(f"| {pc[0]}:{pc[1]} | {dc[0]}:{dc[1]} | {lab} | {med([r['lat_p50'] for r in rs]):.0f} | {med([r['lat_p90'] for r in rs]):.0f} | "
              f"{med([r['lat_p99'] for r in rs]):.0f} ({rng([r['lat_p99'] for r in rs]):.0f}) | {med([r['lat_p99'] for r in rs]) / s0:.2f} | {med(slow):.0f} | "
              f"{med([r['react_p50'] for r in rs]):.0f} | {med([r['react_p99'] for r in rs]):.0f} | {med([r['pre_span_per_call'] for r in rs]):.0f} | "
              f"{med([r['pre_span_per_call'] for r in rs]) / p0:.2f} | {med([r['pre_gap_p50'] for r in rs]):.1f} | {med([r['sm_MHz'] for r in rs]):.0f} | "
              f"{med([r['power_W'] for r in rs]):.0f} | {'' if ex is None else f'{med(ex):.1f}'} | {sum(r['n_bad'] for r in rs)}/{sum(r['n_checked'] for r in rs)} |")

if len(sys.argv) > 2:
    rows = load(os.path.join(sys.argv[2], "yl2.jsonl"))
    print(f"\n### direction 2: {len(rows)} arms")
    alone = defaultdict(list); cells = defaultdict(list); decal = defaultdict(list)
    for r in rows:
        if r["pre"] is None: decal[r["dec"]].append(r); continue
        cells[(r["pre"], r["pol"], r["dec"])].append(r)
    print("decode load alone: | load | us | GB/s | MHz |")
    for k, rs in decal.items():
        print(f"| {k} | {med([r['dec_us'] for r in rs]):.0f} | {med([r['dec_GBs'] for r in rs]):.0f} | {med([r['sm_MHz'] for r in rs]):.0f} |")
    print("| prefill | policy | decode load | prefill us (range) | stretch | clock-norm stretch | MHz | W | decode GB/s (vs alone) |")
    for (pre, pol, dk), rs in sorted(cells.items()):
        base = cells.get((pre, pol, "none"))
        t = med([r["pre_us"] for r in rs]); tb = med([r["pre_us"] for r in base]); mh = med([r["sm_MHz"] for r in rs]); mb = med([r["sm_MHz"] for r in base])
        dg = med([r["dec_GBs"] for r in rs]) if dk != "none" else None
        da = med([r["dec_GBs"] for r in decal[dk]]) if dk in decal else None
        print(f"| {pre} | {pol} | {dk} | {t:.1f} ({rng([r['pre_us'] for r in rs]):.1f}) | {t / tb:.3f} | {t / tb * mh / mb:.3f} | {mh:.0f} | {med([r['power_W'] for r in rs]):.0f} | "
              + (f"{dg:.0f} ({dg / da:.2f})" if dg and da else "") + " |")
