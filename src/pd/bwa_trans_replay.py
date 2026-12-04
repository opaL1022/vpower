"""bwa_trans_replay.py -- 0-SU replay with the GPU-measured setting-change transient (pd/MEASURE.md "BWA 開場中止連鎖", 2026-12-05).
Truth: 971569 + 971669 (via bwa_g2c_replay) + 971754 (G2d; loaded here; nf from its b rows) = 6 truths per pair.
Transient model (measured on 971754: every setting change inside a controller run, windows 1..3 after the change, per component
T_v / T_l): window n after a change reads cont[k] + dl_new + lam_n (dl_old - dl_new) + an extra term bootstrapped from the measured
residuals (centered, scaled so that total variance = measured residual variance, the trace already carrying the steady noise).
The old model (bwa_g2c_replay: window 1 = 0.3 old + 0.7 new, no extra noise) is kept as "final/oldlag" for reference.
Controllers: ES7 (bwa_ctrl4) = final of G2d ((2c) ladder, (A) weights, jump 1.2, SPRT h 6 sigma, v5.1 rules) with
  final : abort B0, warm-up 2P             (a) warm : abort B0, warm-up ceil(margin / eps) windows (margin = 3 sigma / sqrt(P))
  (b) sprt : no budget abort inside a probe (SPRT decides)   (b2) Bh : abort inside a probe only if B < -h
Seeds: 8 bootstrap draws per trace. Reports retention (eq / Dhi / fb, oracle > 0.5 %), lower-bound fails (gain >= -max(nf, 0.0005);
fraction of runs), and the cascade rate = fraction of runs whose gain < half the oracle gain, per cell with oracle > 2 %.
usage: python bwa_trans_replay.py
"""
import json, math, random, re, statistics as st, sys, os
from collections import defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bwa_g2c_replay as G
from bwa_ctrl4 import ES7
from bwa_ctrl2 import ES5
J3 = "971754"; D3 = os.path.join(G.RD, "yk19_971754")
def mean2(recs, i): g = [a for a in recs[2:] if a[4] is not None and a[5] is not None and not a[9]]; return st.mean(a[i] for a in g)
RUNS3 = []
for l in open(f"{D3}/ybw.jsonl"):
    r = json.loads(l); k = r.get("kind"); key = (J3, r.get("rep"), r.get("victim"), r.get("fam"))
    if k == "g2fix": G.FIX[key][r["load"]] = (mean2(r["recs"], 4), mean2(r["recs"], 5))
    if k == "g2cont": G.CONT[key].append([(a[4], a[5]) for a in r["recs"] if a[4] is not None and a[5] is not None and not a[9]])
    if k == "g2lad": G.LAD[key] = r["long"]
    if k == "g2run": RUNS3.append(r)
for l in open(f"{D3}/ybw_an.txt"):
    m = re.match(r"\s+rep (\d) (\S+)\s*\|(\S+)\s+b\s+(\S+)\s+gain\s+(\S+)% \[nf (\S+)%\]", l)
    if m: G.NF[(J3, int(m[1]), m[2], m[3], m[4])] = float(m[6]) / 100
# ---- transient measurement (971754)
TR = {1: [], 2: [], 3: []}; STEADY = []
for key in G.CONT:
    if key[0] != J3: continue
    for c in G.CONT[key]: STEADY += [(a - st.mean(x for x, _ in c), b - st.mean(y for _, y in c)) for a, b in c[2:]]
for r in RUNS3:
    key = (J3, r["rep"], r["victim"], r["fam"]); F = G.FIX[key]; rec = r["recs"]
    for i in range(2, len(rec)):
        if rec[i][1] == rec[i - 1][1] or rec[i - 1][1] not in F or rec[i][1] not in F: continue
        A, B = F[rec[i - 1][1]], F[rec[i][1]]
        for n in (1, 2, 3):
            j = i + n - 1
            if j >= len(rec) or any(rec[t][1] != rec[i][1] for t in range(i, j + 1)) or rec[j][4] is None or rec[j][5] is None or rec[j][9]: continue
            TR[n].append(((A[0] - B[0], A[1] - B[1]), (rec[j][4] - B[0], rec[j][5] - B[1])))
LAM = {}; RES = {}; SDS = (st.pstdev(a for a, _ in STEADY), st.pstdev(b for _, b in STEADY))
for n, L in TR.items():
    lam = []
    for c in (0, 1):
        big = [(d[c], x[c]) for d, x in L if abs(d[c]) > 0.02]
        lam.append(sum(a * b for a, b in big) / sum(a * a for a, b in big))
    LAM[n] = lam
    rs = [tuple(x[c] - lam[c] * d[c] for c in (0, 1)) for d, x in L]
    mu = [st.mean(r[c] for r in rs) for c in (0, 1)]; sd = [st.pstdev(r[c] for r in rs) for c in (0, 1)]
    f = [math.sqrt(max(0.0, 1 - SDS[c] ** 2 / sd[c] ** 2)) for c in (0, 1)]
    RES[n] = [tuple(mu[c] + (r[c] - mu[c]) * f[c] for c in (0, 1)) for r in rs]
def run(var, key, tr, wk, rng, model="gpu"):
    jid, rep, v, fam = key; F = G.FIX[key]; c0 = G.FAML[fam][0]; va = G.VAL[v]
    lad, o = G.ladder("end", key); n = len(lad); dl = {x: (F[x][0] - F[c0][0], F[x][1] - F[c0][1]) for x in lad}
    sig = max(0.01, st.pstdev([a + b for a, b in tr]) / math.sqrt(2))
    kw = dict(G.V51); kw.update(jump=1.2, seq=True, hk=6.0)
    P = 4; m = 3 * sig / math.sqrt(P)
    ab = {"final": "B0", "final/oldlag": "B0", "(a) warm": "B0", "(b) sprt": "sprt", "(b2) Bh": "Bh"}[var]
    ni0 = math.ceil(m / 0.0005) if var == "(a) warm" else None
    c = ES7(n, origin=o, sig=sig, eps=0.0005, wtol=0.0, ni0=ni0, abort=ab, **kw); c._changed = (lambda w, c=c: c.lastw is None)
    mean_tv0 = st.mean(a for a, _ in tr); wfb = (1 / (2 * mean_tv0), 1.0)
    W = {"eq": (1.0, 1.0), "Dhi": (1.0, 0.2), "Phi": (0.2, 1.0), "fb": wfb}[wk]
    Jfix = {x: W[0] * F[x][0] + W[1] * F[x][1] for x in F if x != "pm@64c"}
    latw = va / tr[0][0]; pr = o; prev_old = o; since = 99; outj = []; outc = []
    for k, x in enumerate(tr):
        w = (latw / (2 * va), 1.0) if wk == "fb" else W
        r = c.setting(w); nm = lad[r]
        if r != pr: prev_old = pr; since = 1
        else: since += 1
        if model == "old":
            if since == 1: tv = x[0] + 0.7 * dl[nm][0] + 0.3 * dl[lad[prev_old]][0]; tl = x[1] + 0.7 * dl[nm][1] + 0.3 * dl[lad[prev_old]][1]
            else: tv, tl = x[0] + dl[nm][0], x[1] + dl[nm][1]
        elif since <= 3:
            lam = LAM[since]; e = rng.choice(RES[since]); A_ = dl[lad[prev_old]]
            tv = x[0] + dl[nm][0] + lam[0] * (A_[0] - dl[nm][0]) + e[0]; tl = x[1] + dl[nm][1] + lam[1] * (A_[1] - dl[nm][1]) + e[1]
        else: tv, tl = x[0] + dl[nm][0], x[1] + dl[nm][1]
        clean = (r == o and pr == o); pr = r; c.observe(w, tv, tl)
        if clean and k: latw = 0.7 * latw + 0.3 * (va / tv)
        outj.append(W[0] * tv + W[1] * tl); outc.append(W[0] * x[0] + W[1] * x[1])
    return sum(outj) / sum(outc) - 1, max(Jfix.values()) / Jfix[c0] - 1
VARS = ["final/oldlag", "final", "(a) warm", "(b) sprt", "(b2) Bh"]; WKS = ["eq", "Dhi", "Phi", "fb"]
def main():
    print(f"# transient (971754, n per window 1/2/3 = {len(TR[1])}/{len(TR[2])}/{len(TR[3])}): lambda T_v/T_l "
          + "  ".join(f"w{n} {LAM[n][0]:.3f}/{LAM[n][1]:.3f}" for n in (1, 2, 3))
          + f"; residual sd w1 {st.pstdev(r[0] for r in RES[1]):.4f}/{st.pstdev(r[1] for r in RES[1]):.4f} (extra part), steady sd {SDS[0]:.4f}/{SDS[1]:.4f}")
    RESU = defaultdict(list); NSEED = 8
    for key in sorted(G.CONT):
        jid, rep, v, fam = key
        nf0 = lambda wk: G.NF.get((jid, rep, v, fam, wk), G.NF.get((jid, rep, v, fam, "eq"), 0.0))
        for var in VARS:
            for wk in WKS:
                for ti, tr in enumerate(G.CONT[key]):
                    for s in range(NSEED if var != "final/oldlag" else 1):
                        rng = random.Random(hash((key, ti, s, wk)) & 0xffffffff)
                        g, og = run(var, key, tr, wk, rng, model=("old" if var == "final/oldlag" else "gpu"))
                        RESU[(var, wk)].append(dict(v=v, fam=fam, jid=jid, rep=rep, g=g, og=og, ok=g >= -max(nf0(wk), 0.0005)))
    print("\n| variant | retention eq | Dhi | fb | all (median／mean) | lower-bound fail rate eq/Dhi/Phi/fb | cascade rate (gain < oracle/2, oracle > 2 %) eq/Dhi/fb | s8x4|pmoe eq cascade |")
    print("|--|--|--|--|--|--|--|--|")
    for var in VARS:
        def ret(wks):
            rr = [x["g"] / x["og"] for wk in wks for x in RESU[(var, wk)] if x["og"] > 0.005]; return st.median(rr), st.mean(rr)
        fr = [sum(1 for x in RESU[(var, wk)] if not x["ok"]) / len(RESU[(var, wk)]) for wk in WKS]
        cr = []
        for wk in ("eq", "Dhi", "fb"):
            L = [x for x in RESU[(var, wk)] if x["og"] > 0.02]; cr.append(sum(1 for x in L if x["g"] < x["og"] / 2) / len(L))
        L = [x for x in RESU[(var, "eq")] if x["v"] == "s8x4" and x["fam"] == "pmoe"]
        sc = sum(1 for x in L if x["g"] < x["og"] / 2) / len(L)
        a = ret(("eq", "Dhi", "fb"))
        print(f"| {var} | {ret(('eq',))[0]:.2f} | {ret(('Dhi',))[0]:.2f} | {ret(('fb',))[0]:.2f} | {a[0]:.2f}／{a[1]:.2f} | "
              + "/".join(f"{f * 100:.1f}%" for f in fr) + " | " + "/".join(f"{c_ * 100:.1f}%" for c_ in cr) + f" | {sc * 100:.1f}% |")
    print("\n== per pair eq mean gain (all truths x seeds): " )
    for v, fam in G.PAIRS:
        print(f"   {v}|{fam}: " + "  ".join(f"{var} {st.mean(x['g'] for x in RESU[(var, 'eq')] if x['v'] == v and x['fam'] == fam) * 100:+.2f}" for var in VARS))
    print("\n== failing cells (fraction of runs, worst gain) per variant")
    for var in VARS:
        agg = defaultdict(list)
        for wk in WKS:
            for x in RESU[(var, wk)]: agg[(x["v"], x["fam"], wk)].append(x)
        bad = [(k, sum(1 for x in l if not x["ok"]) / len(l), min(x["g"] for x in l)) for k, l in agg.items() if any(not x["ok"] for x in l)]
        print(f"   {var}: " + "; ".join(f"{k[0]}|{k[1]} {k[2]} {f * 100:.0f}% (worst {g * 100:+.2f}%)" for k, f, g in sorted(bad, key=lambda t: -t[1])[:8]))
    # ES7 default == ES5 check
    key0 = sorted(G.CONT)[0]; tr0 = G.CONT[key0][0]; a1, a2 = [], []
    for nm_, sink in (("es5", a1), ("es7", a2)):
        c = ES5(9, origin=4, sig=0.02, eps=0.0005, seq=True, hk=6.0, **{k: v for k, v in G.V51.items()}) if nm_ == "es5" else ES7(9, origin=4, sig=0.02, eps=0.0005, seq=True, hk=6.0, **G.V51)
        for k, x in enumerate(tr0):
            w = (1.0, 0.2) if (k // 40) % 2 else (1.0, 1.0); r = c.setting(w); sink.append(r); c.observe(w, x[0] + 0.01 * (r - 4) * (k % 3), x[1] - 0.005 * abs(r - 4))
    print(f"\n# ES7(default) == ES5 on a trace with weight changes: {a1 == a2}")
if __name__ == "__main__":
    main()
