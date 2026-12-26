"""smemfit_an.py -- analysis of smemfit.py (rules fixed before the job; docs/smem-footprint-prereg.md). usage: python3 smemfit_an.py OUT
T_v = decode layer rate / mean decode-alone rate of the same rep; T_l = prefill layer rate / C72-alone rate of the same rep and T
  (so a config whose prefill is slower on its own is charged for it). J = T_v + T_l. All cells: every rep is listed, medians across reps.
"""
import json, os, statistics as st, sys
R = [json.loads(l) for l in open(os.path.join(sys.argv[1], "sf_main.jsonl"))]
A = [x for x in R if x["kind"] == "arm" and x["label"] != "warm"]
nd = [x["complete_reps"] for x in R if x["kind"] == "done"]; reps = list(range(nd[0])) if nd else []
print("complete reps", len(reps), "| arms", len(A), "| stops", [x["msg"] for x in R if x["kind"] == "stop"])
if not reps: sys.exit("no complete rep: nothing to judge")
CF = ["C72", "C48", "C96", "C80a", "C80b", "C80c"]; TS = (2048, 8192); BSS = (32, 128); med = st.median
def g(label, rep): return [x for x in A if x["label"] == label and x["rep"] == rep]
ref = {(bs, r): st.mean(x["dec_rate"] for x in g(f"D|bs{bs}", r)) for bs in BSS for r in reps}
refm = {(bs, r): st.mean(x["dec_seg_us"]["MOE"]["all"][1] for x in g(f"D|bs{bs}", r)) for bs in BSS for r in reps}
al = {(T, c, r): g(f"P{T}:{c}|alone", r)[0] for T in TS for c in CF for r in reps}
f = lambda v, p=3: "n/a" if v is None else f"{v:.{p}f}"
print("\n## prefill alone (rate relative to C72; per rep)")
for T in TS:
    for c in CF:
        v = [al[T, c, r]["pre_rate"] / al[T, "C72", r]["pre_rate"] for r in reps]; x = al[T, c, reps[0]]
        print(f"T{T} {c:5s} rate {med(v):.3f} {[round(q, 3) for q in v]} seg us { {k: round(q) for k, q in x['pre_seg_us'].items()} } clk {f(x['clk'], 0)} W {f(x['pw'], 0)} cap {f(x['cap_frac'], 2)}")
print("\n## decode alone")
for bs in BSS:
    x = g(f"D|bs{bs}", reps[0])[0]; print(f"bs{bs} layer {x['dec_mean_us']:.1f} us MOE {x['dec_seg_us']['MOE']['all'][1]:.1f} us clk {f(x['clk'], 0)} W {f(x['pw'], 0)} cap {f(x['cap_frac'], 2)}")
cell = {}
def row(T, bs, lab, r):
    x = g(lab, r)[0]; on = x["dec_seg_us"]["MOE"]["on_MOE"]
    return dict(tv=x["dec_rate"] / ref[bs, r], tl=x["pre_rate"] / al[T, "C72", r]["pre_rate"], moe=(1 - refm[bs, r] / on[1]) if on[1] else None, non=on[0], clk=x["clk"], pw=x["pw"],
                cap=x["cap_frac"], j=x["joule"])
print("\n## co-run (medians; J per rep). moe_loss = 1 - alone/on for decode MOE fully covered by prefill MOE")
for T in TS:
    for bs in BSS:
        for lab in [f"P{T}:{c}|bs{bs}" for c in CF] + [f"P{T}:C72@d{d:.2f}|bs{bs}" for d in (0.85, 0.70, 0.55)]:
            rs = [row(T, bs, lab, r) for r in reps]; cell[lab] = rs; ml = [x["moe"] for x in rs if x["moe"] is not None]
            print(f"{lab:26s} T_v {med(x['tv'] for x in rs):.3f} T_l {med(x['tl'] for x in rs):.3f} J {[round(x['tv'] + x['tl'], 3) for x in rs]} "
                  f"moe_loss {f(med(ml) if ml else None)} (n {rs[0]['non']}) clk {f(rs[0]['clk'], 0)} W {f(rs[0]['pw'], 0)} cap {f(rs[0]['cap'], 2)}")
def duty_tl(T, bs, r, tv):
    """T_l of the C72 duty curve at decode protection tv (linear; None outside the measured range)"""
    p = sorted((cell[l][r]["tv"], cell[l][r]["tl"]) for l in [f"P{T}:C72|bs{bs}"] + [f"P{T}:C72@d{d:.2f}|bs{bs}" for d in (0.85, 0.70, 0.55)])
    for (x0, y0), (x1, y1) in zip(p, p[1:]):
        if x0 <= tv <= x1: return y0 + (y1 - y0) * (tv - x0) / max(1e-9, x1 - x0)
    return None
print("\n## verdicts (rules fixed before the job)")
for c in CF[1:]:
    win = lose = beat = mech = 0; det = []
    for T in TS:
        for bs in BSS:
            b = cell[f"P{T}:C72|bs{bs}"]; m = cell[f"P{T}:{c}|bs{bs}"]; ctl = cell[f"P{T}:C96|bs{bs}"]
            dj = [m[r]["tv"] + m[r]["tl"] - b[r]["tv"] - b[r]["tl"] for r in reps]; win += all(x > 0.02 for x in dj); lose += all(x < -0.02 for x in dj)
            du = [duty_tl(T, bs, r, m[r]["tv"]) for r in reps]; dd = [m[r]["tl"] - du[r] if du[r] is not None else None for r in reps]; beat += all(x is not None and x > 0.02 for x in dd)
            ok = [m[r]["moe"] is not None and all(z[r]["moe"] is not None and m[r]["moe"] <= 0.8 * z[r]["moe"] for z in (b, ctl)) for r in reps]; mech += all(ok)
            det.append(f"T{T}/bs{bs} dJ {[round(x, 3) for x in dj]} vs duty {[None if x is None else round(x, 3) for x in dd]}")
    v = "WORTH A SERVING TEST" if win >= 3 and lose == 0 and beat >= 3 else "NO"
    print(f"{c}: dJ>0.02 in {win}/4 cells, worse in {lose}/4, beats duty pacing in {beat}/4, decode-MOE loss cut >=20% vs C72 and C96 in {mech}/4 -> {v}"); [print("     ", x) for x in det]
