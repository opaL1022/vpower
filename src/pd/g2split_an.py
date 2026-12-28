"""g2split_an.py -- analysis of g2split.py (rules fixed before the job; docs/g2-split-prereg.md). usage: python3 g2split_an.py OUT
T_v = decode layer rate / same decode variant alone (mean of the 3 references of that rep); T_l = prefill layer rate / C72 alone with the same prefill variant."""
import json, os, statistics as st, sys
R = [json.loads(l) for l in open(os.path.join(sys.argv[1], "g2_main.jsonl"))]; A = [x for x in R if x["kind"] == "arm" and x["label"] != "warm"]
nd = [x["complete_reps"] for x in R if x["kind"] == "done"]; reps = list(range(nd[0])) if nd else []; med = st.median
print("complete reps", len(reps), "| arms", len(A), "| stops", [x["msg"] for x in R if x["kind"] == "stop"])
if not reps: sys.exit("no complete rep: nothing to judge")
IX = {}
for x in A: IX.setdefault((x["label"], x["rep"]), []).append(x)
g = lambda lab, r: IX[lab, r][0]
CELLS = [(T, bs) for T in (2048, 8192) for bs in (32, 128)]; ORD = ("q1", "dg1", "G1", "att", "q2", "dg2", "cp", "G2", "moe")
def rseg(k, r):
    X = [x["seg"] for x in IX[f"D|{k}", r]]; return {s: st.mean(x[s]["mean"] for x in X) for s in X[0]}
def extra(T, c, pv, dv, bs, r):
    b = rseg(f"{dv}{bs}", r); x = g(f"P{T}:{c}:{pv}|{dv}{bs}", r)["seg"]; return {s: x[s]["mean"] - b[s] for s in b}
def tv(lab, k, r): return g(lab, r)["dec_rate"] / st.mean(x["dec_rate"] for x in IX[f"D|{k}", r])
def tl(lab, T, pv, r): return g(lab, r)["pre_rate"] / g(f"P{T}:C72:{pv}|alone", r)["pre_rate"]
g2 = lambda e: sum(e.get(s, 0) for s in ("q2", "dg2", "cp", "G2"))
print("\n## decode alone, us per segment (rep 0)")
for k in [f"{v}{bs}" for bs in (32, 128) for v in ("Cc", "Cf", "K", "N")]: print(f"{k:6s}", {s: round(v, 1) for s, v in rseg(k, 0).items()}, "layer", round(g(f"D|{k}", 0)["dec_mean_us"], 1))
print("\n## prefill alone (rate vs C72 of the same variant)")
for T in (2048, 8192):
    print(f"T{T} copy vs no-copy rate {med(g(f'P{T}:C72:c|alone', r)['pre_rate'] / g(f'P{T}:C72:n|alone', r)['pre_rate'] for r in reps):.3f} seg us", {k: round(v) for k, v in g(f"P{T}:C72:c|alone", 0)["pre_seg_us"].items()})
    for c in ("C96", "C80b", "C80c"): print(f"T{T} {c:5s} {[round(tl(f'P{T}:{c}:n|alone', T, 'n', r), 3) for r in reps]}")
print("\n## C72: extra us per decode layer by segment (median over reps)")
for T, bs in CELLS:
    for dv, pv in (("Cc", "c"), ("Cf", "c"), ("Cf", "n"), ("K", "c"), ("K", "n"), ("N", "c"), ("N", "n")):
        E = [extra(T, "C72", pv, dv, bs, r) for r in reps]; lab = f"P{T}:C72:{pv}|{dv}{bs}"; m = {s: med(e[s] for e in E) for s in ORD if s in E[0]}
        print(f"{lab:22s} T_v {med(tv(lab, f'{dv}{bs}', r) for r in reps):.3f} T_l {med(tl(lab, T, pv, r) for r in reps):.3f} total {med(sum(e.values()) for e in E):6.1f} ", {s: round(v, 1) for s, v in m.items()})
print("\n## who is running when the op starts: [n, mean us, share ending within -5..+20 us of that prefill kernel's end], rep 0")
for T, bs in CELLS:
    for dv, pv, ss in (("Cf", "c", ("dg1", "dg2", "cp")), ("N", "n", ("dg1", "dg2", "moe"))):
        for s in ss: print(f"P{T}:{pv}|{dv}{bs} {s:4s}", {k: [v[0], round(v[1], 1), round(v[2], 2)] for k, v in g(f"P{T}:C72:{pv}|{dv}{bs}", 0)["seg"][s]["at"].items()})
print("\n## verdict 1: which op in the G2 segment")
cp = gm = rm = kp = infl = 0
for T, bs in CELLS:
    A1 = [extra(T, "C72", "c", "Cf", bs, r) for r in reps]; N1 = [extra(T, "C72", "n", "N", bs, r) for r in reps]
    sc = [e["cp"] / g2(e) for e in A1]; sd = [e["dg2"] / g2(e) for e in A1]; rr = [g2(n) / g2(e) for n, e in zip(N1, A1)]; tot = [sum(n.values()) / sum(e.values()) for n, e in zip(N1, A1)]
    cp += all(x >= 0.7 for x in sc); gm += all(x >= 0.7 for x in sd); rm += all(x <= 0.3 for x in rr); kp += all(x >= 0.7 for x in rr); infl += all(x <= 0.7 for x in tot)
    print(f"T{T}/bs{bs} share of G2 extra: copy {[round(x, 2) for x in sc]} gemm {[round(x, 2) for x in sd]} | no-copy / copy: G2 extra {[round(x, 2) for x in rr]} whole layer {[round(x, 2) for x in tot]}")
v1 = "COPY (harness artifact)" if cp >= 3 and rm >= 3 else "DEEPGEMM" if gm >= 3 and kp >= 3 else "MIXED"
print(f"copy share >=0.7 in {cp}/4, removed in {rm}/4 | gemm share >=0.7 in {gm}/4, stays in {kp}/4 -> {v1}")
print(f"whole-layer extra falls >=30 % without copies in {infl}/4 cells -> harness copies {'INFLATED the decode loss' if infl >= 3 else 'did not clearly inflate the decode loss'}")
print("\n## verdict 2: smemfit configs again, no copies (same rule as docs/smem-footprint-prereg.md)")
def cell(T, c, bs, r, d=""): lab = f"P{T}:{c}:n{d}|N{bs}"; return tv(lab, f"N{bs}", r), tl(lab, T, "n", r)
def duty(T, bs, r, v):
    p = sorted(cell(T, "C72", bs, r, d) for d in ("", "@d0.85", "@d0.70", "@d0.55"))
    for (x0, y0), (x1, y1) in zip(p, p[1:]):
        if x0 <= v <= x1: return y0 + (y1 - y0) * (v - x0) / max(1e-9, x1 - x0)
    return p[-1][1] if v > p[-1][0] else None      # protects decode more than every duty point: must still give more prefill than the last one
for T, bs in CELLS: print(f"T{T}/bs{bs} C72 J {[round(sum(cell(T, 'C72', bs, r)), 3) for r in reps]} | duty .85/.70/.55 J {[round(med(sum(cell(T, 'C72', bs, r, d)) for r in reps), 3) for d in ('@d0.85', '@d0.70', '@d0.55')]}")
for c in ("C96", "C80b", "C80c"):
    w = l = b = 0; det = []
    for T, bs in CELLS:
        m = [cell(T, c, bs, r) for r in reps]; dj = [sum(x) - sum(cell(T, "C72", bs, r)) for x, r in zip(m, reps)]; du = [duty(T, bs, r, x[0]) for x, r in zip(m, reps)]
        dd = [None if u is None else x[1] - u for x, u in zip(m, du)]; w += all(x > 0.02 for x in dj); l += all(x < -0.02 for x in dj); b += all(x is not None and x > 0.02 for x in dd)
        det.append(f"T{T}/bs{bs} T_v {med(x[0] for x in m):.3f} T_l {med(x[1] for x in m):.3f} dJ {[round(x, 3) for x in dj]}")
    print(f"{c}: better in {w}/4, worse in {l}/4, beats duty pacing in {b}/4 -> {'WORTH A SERVING TEST' if w >= 3 and l == 0 and b >= 3 else 'NO'}"); [print("     ", x) for x in det]
print("\n## reproduction of job 1135025 (Cc, prefill copy): T_v then / now")
for (T, bs), o in zip(CELLS, (0.534, 0.645, 0.298, 0.415)): n = med(tv(f"P{T}:C72:c|Cc{bs}", f"Cc{bs}", r) for r in reps); print(f"T{T}/bs{bs} {o:.3f} / {n:.3f} {'ok' if abs(n - o) <= 0.05 else 'DIFFERS'}")
