"""yld_g2_an.py -- analysis for yld_g2.py (BWA G2; pre-registration pd/MEASURE.md "BWA G2"). usage: python yld_g2_an.py DIR
Per rep and pair: fixed rungs give mean (T_v, T_l) per setting (first 2 windows dropped). For every controller run:
  J_ctrl = mean over its windows of w_v T_v + w_l T_l (the weights it actually used);
  J_cont = same weights applied to the fixed contention rung's mean T's; J_or = best fixed rung under the same weights (ex post);
  feedback cell (fb): all three use the contention-state weights w = (L_inf / SLO, 1) (a common yardstick), plus victim SLO
  attainment (share of victim chunks <= SLO) and mean T_load are reported.
  gain = J_ctrl / J_cont - 1; retention = (J_ctrl - J_cont) / (J_or - J_cont) when the oracle gain > 0.5 %;
  noise floor nf = 2 sqrt(se_ctrl^2 + se_cont^2) / J_cont, se = per-window std / sqrt(windows).
  verdict per cell (pre-registered): pass if gain >= -nf in every rep."""
import json, math, statistics as st, sys
from collections import defaultdict
D = sys.argv[1]
R = [json.loads(l) for l in open(f"{D}/ybw.jsonl")]
cal = next((r for r in R if r.get("kind") == "g2cal"), {}); VAL = cal.get("victims", {}); SLOX = cal.get("slo_x", 2.0)
for k in ("gate",):
    x = next((r for r in R if r.get("kind") == k), None)
    if x: print(f"{k}: " + json.dumps({a: b for a, b in x.items() if a != "kind"}))
FIX = defaultdict(dict); RUN = defaultdict(dict)
for r in R:
    if r.get("kind") == "g2fix": FIX[(r["rep"], r["victim"], r["fam"])][r["rung"]] = r
    if r.get("kind") == "g2run": RUN[(r["rep"], r["victim"], r["fam"])][(r["ctrl"], r["wk"])] = r
def good(recs, drop=0): return [a for a in recs[drop:] if a[4] is not None and a[5] is not None]
def se(x): return st.pstdev(x) / math.sqrt(len(x)) if len(x) > 1 else 0.0
OUT = defaultdict(list)
print("\n== fixed rungs (mean T_v, T_l, J_eq) per rep")
for key in sorted(FIX):
    rep, v, fam = key; F = FIX[key]
    print(f"-- rep {rep} {v}|{fam}: " + "  ".join(f"{F[i]['load']} {st.mean(a[4] for a in good(F[i]['recs'], 2)):.3f}/{st.mean(a[5] for a in good(F[i]['recs'], 2)):.3f}"
                                              for i in sorted(F) if good(F[i]['recs'], 2)))
print("\n== controller runs: gain vs contention [noise floor], retention of the oracle gain, verdict (gain >= -nf)")
for key in sorted(RUN):
    rep, v, fam = key; F = FIX.get(key, {})
    TM = {i: (st.mean(a[4] for a in good(F[i]["recs"], 2)), st.mean(a[5] for a in good(F[i]["recs"], 2))) for i in F if good(F[i]["recs"], 2)}
    if 0 not in TM: continue
    va = VAL.get(v); wfb = ((va / TM[0][0]) / (SLOX * va), 1.0) if va else (1.0, 1.0)
    for (c, wk), r in sorted(RUN[key].items()):
        g = good(r["recs"])
        if not g: continue
        W = [(a[2], a[3]) for a in g] if wk != "fb" else [wfb] * len(g)
        jc = [w[0] * a[4] + w[1] * a[5] for w, a in zip(W, g)]
        Jc = st.mean(jc)
        Jcont = st.mean(w[0] * TM[0][0] + w[1] * TM[0][1] for w in W)
        Jr = {i: st.mean(w[0] * t[0] + w[1] * t[1] for w in W) for i, t in TM.items()}
        orc = max(Jr, key=Jr.get); Jo = Jr[orc]
        wm = (st.mean(w[0] for w in W), st.mean(w[1] for w in W))
        g0 = good(F[0]['recs'], 2)
        nf = 2 * math.sqrt(se(jc) ** 2 + se([wm[0] * b[4] + wm[1] * b[5] for b in g0]) ** 2) / Jcont
        gain = Jc / Jcont - 1; og = Jo / Jcont - 1
        ret = (Jc - Jcont) / (Jo - Jcont) if og > 0.005 else None
        extra = ""
        if wk == "fb" and va:
            vd = [x for a in r["recs"] for x in a[8]]
            extra = f"  SLO hit {sum(1 for x in vd if x <= SLOX * va) / max(1, len(vd)):.2f}  T_l {st.mean(a[5] for a in g):.3f}"
        rungs = [a[1] for a in r["recs"]]
        print(f"   rep {rep} {v:8s}|{fam:6s} {c:6s} {wk:5s} gain {gain * 100:+6.2f}% [nf {nf * 100:.2f}%]  oracle {F[orc]['load']} {og * 100:+6.2f}%  "
              f"retention {('%.2f' % ret) if ret is not None else '—':>5s}  -> {'PASS' if gain >= -nf else 'FAIL'}  "
              f"windows {len(g)}  capped {sum(1 for x in rungs if x) / len(rungs):.2f}{extra}"
              + (f"  probes {r.get('probes')} aborts {r.get('aborts')} resets {r.get('resets')}" if c == "v41" else ""))
        OUT[(v, fam, c, wk)].append((gain, nf, ret, og))
print("\n== verdict per cell (pre-registered: pass in every rep) and median retention")
for c in ("v41", "beaver"):
    fails = [k for k, xs in OUT.items() if k[2] == c and any(g < -nf for g, nf, _, _ in xs)]
    rets = [r for k, xs in OUT.items() if k[2] == c for _, _, r, _ in xs if r is not None]
    gains = [g for k, xs in OUT.items() if k[2] == c for g, _, _, _ in xs]
    print(f"   {c:6s}: cells {len([k for k in OUT if k[2] == c])}, failing {len(fails)} {fails}; median retention {st.median(rets) if rets else float('nan'):.2f} "
          f"(n {len(rets)}); median gain {st.median(gains) * 100:+.2f}%")
ov = [r for r in R if r.get("kind") == "overhead"]
if ov:
    names = list(ov[0]["us_per_call"].keys()); allr = {n: [] for n in names}
    for r in ov:
        for n in names: allr[n] += r["us_per_call"][n]
    print("\n== origin overhead (as G1b): " + ", ".join(f"{n} {(st.median([x / y - 1 for x, y in zip(allr[n], allr['plain'])])) * 100:+.3f}%" for n in names if n != "plain"))
