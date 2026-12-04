"""yld_dec_an.py -- analysis of yld_dec.py (pre-registration pd/MEASURE.md "干擾分解"). usage: python yld_dec_an.py DIR
Per pressurer: mean over reps of T_v (3 victims), probe waits (us from the victim launch stamp: first / median / last block start,
probe kernel end), chase ns per hop, clk MHz.
Decomposition of the victim loss L = 1 - T_v for each pair (pre-registered):
  stream family (all = inf):  (a) DRAM = 1 - T(meml); (c) residency = 1 - T(occ_str); (b) issue = T(occ_str) - T(alu_str);
                              (d) L2 / crossbar / LSU = T(occ_str) - T(l2_str); (e) clock = 1 - MHz(inf) / MHz(none)
  pmoe family (all = pmoe):   same with meml_pm, occ_pm, alu_pm, l2_pm
  additivity: a + b + c + d vs L(all); reported as sum / L(all) (interaction = L(all) - sum).
  residency probe: added wait (median block start, on - alone) and added time-to-last-block-start; latency x = chase(on) / chase(none).
"""
import json, statistics as st, sys
D = sys.argv[1]
R = [json.loads(l) for l in open(f"{D}/ybw.jsonl")]
for k in ("gate", "deccal"):
    x = next((r for r in R if r.get("kind") == k), None)
    if x: print(f"{k}: " + json.dumps({a: b for a, b in x.items() if a != "kind"})[:1500])
DEC = [r for r in R if r.get("kind") == "dec"]
V = ("s8x4", "v6_128", "moe_128")
P = {}
for r in DEC: P.setdefault(r["press"], []).append(r)
def m(pn, f):
    xs = [f(r) for r in P.get(pn, [])]
    return st.mean(xs) if xs else float("nan")
def sd(pn, f):
    xs = [f(r) for r in P.get(pn, [])]
    return st.pstdev(xs) if len(xs) > 1 else float("nan")
print("\n== per pressurer (mean over reps; [rep std])")
print("| pressurer | T s8x4 | T v6 | T moe | probe s8x4 med/last us | probe v6 med/last | probe moe med/last | chase ns | clk MHz | smi MHz |")
print("|--|--|--|--|--|--|--|--|--|--|")
order = ["none", "inf", "meml", "occ_str", "alu_str", "l2_str", "pmoe", "meml_pm", "occ_pm", "alu_pm", "l2_pm"]
for pn in order:
    if pn not in P: continue
    T = [f"{m(pn, lambda r: r['T_' + v]['T']):.3f} [{sd(pn, lambda r: r['T_' + v]['T']):.3f}]" for v in V]
    pr = [f"{m(pn, lambda r: r['probe_' + v]['med']):.1f}/{m(pn, lambda r: r['probe_' + v]['last']):.1f}" for v in V]
    print(f"| {pn} | " + " | ".join(T) + " | " + " | ".join(pr)
          + f" | {m(pn, lambda r: r['chase_ns']):.0f} | {m(pn, lambda r: r['clk_MHz']):.0f} | {m(pn, lambda r: r['smi_MHz'] or 0):.0f} |")
print("\n== decomposition of L = 1 - T_v (pre-registered single-source definitions)")
print("| pair | L(all) | (a) DRAM | (b) issue | (c) residency | (d) L2/xbar | (e) clock | a+b+c+d | sum / L | probe +wait med / last (us) | latency x |")
print("|--|--|--|--|--|--|--|--|--|--|--|")
for fam, allp, meml, occ, alu, l2 in (("stream", "inf", "meml", "occ_str", "alu_str", "l2_str"), ("pmoe", "pmoe", "meml_pm", "occ_pm", "alu_pm", "l2_pm")):
    for v in V:
        T = lambda pn: m(pn, lambda r: r["T_" + v]["T"])
        L = 1 - T(allp); a = 1 - T(meml); c = 1 - T(occ); b = T(occ) - T(alu); d = T(occ) - T(l2)
        e = 1 - m(allp, lambda r: r["clk_MHz"]) / m("none", lambda r: r["clk_MHz"])
        s = a + b + c + d
        pw = m(allp, lambda r: r["probe_" + v]["med"]) - m("none", lambda r: r["probe_" + v]["med"])
        pl = m(allp, lambda r: r["probe_" + v]["last"]) - m("none", lambda r: r["probe_" + v]["last"])
        lat = m(allp, lambda r: r["chase_ns"]) / m("none", lambda r: r["chase_ns"])
        print(f"| {v}｜{fam} | {L:.3f} | {a:.3f} | {b:.3f} | {c:.3f} | {d:.3f} | {e:.3f} | {s:.3f} | {s / L if L > 0.005 else float('nan'):.2f} | "
              f"{pw:+.1f} / {pl:+.1f} | {lat:.2f} |")
print("\n== single-source probes of each pressurer (residency wait and latency)")
for pn in order:
    if pn not in P: continue
    print(f"   {pn:8s} latency x {m(pn, lambda r: r['chase_ns']) / m('none', lambda r: r['chase_ns']):.2f}  "
          + "  ".join(f"{v} wait med {m(pn, lambda r: r['probe_' + v]['med']) - m('none', lambda r: r['probe_' + v]['med']):+.1f} us "
                      f"last {m(pn, lambda r: r['probe_' + v]['last']) - m('none', lambda r: r['probe_' + v]['last']):+.1f} us" for v in V))
