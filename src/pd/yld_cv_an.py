"""yld_cv_an.py -- analysis of yld_cv.py (pre-registration pd/MEASURE.md "carveout 驗證"). usage: python yld_cv_an.py DIR
Per pressurer (formal stage, mean over reps): T_v and probe waits (median block start, us from the launch stamp, on - none) for s8x4 / v6 / moe.
Pre-registered verdict per base in {occ_str, meml, inf} and variant in {max, dsm}, for v6 and moe:
  wait recovered = (wait_base - wait_var) / wait_base   (wait = on - none, median block start)
  T recovered    = (T_var - T_base) / (1 - T_base)
  carveout hypothesis SUPPORTED for a pair if the max variant recovers >= 70 % of the wait; REJECTED if it recovers < 30 %; else partial.
  s8x4 control: |T_var - T_base| <= 0.02 expected.
"""
import json, statistics as st, sys
D = sys.argv[1]
R = [json.loads(l) for l in open(f"{D}/ybw.jsonl")]
for k in ("gate", "deccal", "smokecheck"):
    x = next((r for r in R if r.get("kind") == k), None)
    if x: print(f"{k}: " + json.dumps({a: b for a, b in x.items() if a != "kind"})[:1500])
P = {}
for r in R:
    if r.get("kind") == "dec": P.setdefault(r["press"], []).append(r)
V = ("s8x4", "v6_128", "moe_128")
m = lambda pn, f: st.mean([f(r) for r in P[pn]]) if P.get(pn) else float("nan")
T = lambda pn, v: m(pn, lambda r: r["T_" + v]["T"])
W = lambda pn, v: m(pn, lambda r: r["probe_" + v]["med"]) - m("none", lambda r: r["probe_" + v]["med"])
print(f"\nreps per pressurer: { {k: len(x) for k, x in P.items()} }")
print("\n| pressurer | T s8x4 | T v6 | T moe | wait s8x4 | wait v6 | wait moe | chase ns | clk |")
print("|--|--|--|--|--|--|--|--|--|")
for pn in ["none", "occ_str", "occ_str_max", "occ_str_dsm", "meml", "meml_max", "meml_dsm", "inf", "inf_max", "inf_dsm"]:
    if pn not in P: continue
    print(f"| {pn} | " + " | ".join(f"{T(pn, v):.3f}" for v in V) + " | " + " | ".join(f"{W(pn, v):+.1f}" for v in V)
          + f" | {m(pn, lambda r: r['chase_ns']):.0f} | {m(pn, lambda r: r['clk_MHz']):.0f} |")
print("\n| base → variant | victim | wait base → var (us) | wait recovered | T base → var | T recovered | verdict |")
print("|--|--|--|--|--|--|--|")
for b in ("occ_str", "meml", "inf"):
    for sfx in ("max", "dsm"):
        vn = f"{b}_{sfx}"
        for v in V:
            wb, wv, tb, tv = W(b, v), W(vn, v), T(b, v), T(vn, v)
            wr = (wb - wv) / wb if wb > 5 else float("nan"); tr = (tv - tb) / (1 - tb) if 1 - tb > 0.02 else float("nan")
            if v == "s8x4": ver = "control ok" if abs(tv - tb) <= 0.02 else "CONTROL MOVED"
            elif sfx != "max": ver = "(dsm, report only)"
            else: ver = "SUPPORTED" if wr >= 0.7 else ("REJECTED" if wr < 0.3 else "partial")
            print(f"| {b} → {sfx} | {v} | {wb:+.1f} → {wv:+.1f} | {wr:.2f} | {tb:.3f} → {tv:.3f} | {tr:.2f} | {ver} |")
