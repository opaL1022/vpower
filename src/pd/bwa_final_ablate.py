"""bwa_final_ablate.py (Phi = (0.2, 1.0) added for the model gate; Phi nf falls back to the eq nf; retention columns exclude Phi) -- 0-SU re-ablation under the corrected fb weights (pd/MEASURE.md "BWA 最終版消融", 2026-12-05).
Truth / harness as bwa_g2c_replay.py (971569 + 971669, 4 truths per pair). Base = "final": ES5 on the (2c) ladder ("end"), weight
definition (A) for fb (w from contention windows only, warm start, no reset on a weight change), jump threshold 1.2 (chosen on these
data), eps 0.0005, v5.1 rules (lag, lossmem, backoff, model gate). Variants change one thing each. Lower bound per cell:
gain >= -max(nf, 0.0005) (the user's criterion; eps of the criterion stays 0.0005 when the controller's eps is changed).
Rule: a rule is cut if removing it breaks no cell and costs < 0.02 median retention (short and long episodes).
usage: python bwa_final_ablate.py [--long]
"""
import argparse, math, statistics as st, sys, os
from collections import defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bwa_g2c_replay as G
from bwa_ctrl import ES41, Beaver
from bwa_ctrl2 import ES5
class NoReset:
    def _changed(self, w): return self.lastw is None
class ES5n(NoReset, ES5): pass
BASE = dict(lad="end", feed="A", jump=1.2, eps=0.0005, kind="es5")
VAR = {
    "final": {}, "-lossmem": dict(lossmem=False), "-lag": dict(lag=False), "eps0.001": dict(eps=0.001),
    "+sprt6": dict(seq=True, hk=6.0), "+rprop": dict(rprop=True), "+cool": dict(cool=True),
    "-backoff": dict(backoff=False), "-gate": dict(gate=False),
    "sprt6-lossmem": dict(seq=True, hk=6.0, lossmem=False), "sprt6-lag": dict(seq=True, hk=6.0, lag=False), "sprt6+cool": dict(seq=True, hk=6.0, cool=True),
    "b(GPU now)": dict(lad="b", feed="live", jump=3.0), "beaver(A)": dict(kind="beaver"), "beaver(live)": dict(kind="beaver", feed="live"),
}
CTRLK = ("lossmem", "lag", "seq", "hk", "rprop", "cool", "backoff", "gate")
def run(var, key, tr, wk):
    cfg = dict(BASE); cfg.update(VAR[var]); jid, rep, v, fam = key; F = G.FIX[key]; c0 = G.FAML[fam][0]; va = G.VAL[v]
    if cfg["kind"] == "beaver": lad, o = G.LAD[key], 0
    else: lad, o = G.ladder(cfg["lad"], key)
    n = len(lad); dl = {x: (F[x][0] - F[c0][0], F[x][1] - F[c0][1]) for x in lad}
    sig = max(0.01, st.pstdev([a + b for a, b in tr]) / math.sqrt(2))
    A = cfg["feed"] == "A"
    kw = dict(G.V51); kw["jump"] = cfg["jump"]; kw.update({k: cfg[k] for k in CTRLK if k in cfg})
    if cfg["kind"] == "beaver": c = Beaver(n)
    elif A or wk != "fb": c = (ES5n if A else ES5)(n, origin=o, sig=sig, eps=cfg["eps"], wtol=0.0, **kw)
    else: c = ES5(n, origin=o, sig=sig, eps=cfg["eps"], wtol=0.25, **kw)
    mean_tv0 = st.mean(a for a, _ in tr); wfb = (1 / (2 * mean_tv0), 1.0)
    W = {"eq": (1.0, 1.0), "Dhi": (1.0, 0.2), "Phi": (0.2, 1.0), "fb": wfb}[wk]
    Jfix = {x: W[0] * F[x][0] + W[1] * F[x][1] for x in F if x != "pm@64c"}
    lat = va / 0.35; latw = va / tr[0][0]; pr = o; outj = []; outc = []; conv = None
    best_own = max(lad, key=lambda x: Jfix[x])
    for k, x in enumerate(tr):
        if wk != "fb": w = W
        elif A: w = (latw / (2 * va), 1.0)
        else: w = (lat / (2 * va), 1.0)
        r = c.setting(w); nm = lad[r]
        if r != pr: tv = x[0] + (1 - G.LAGF) * dl[nm][0] + G.LAGF * dl[lad[pr]][0]; tl = x[1] + (1 - G.LAGF) * dl[nm][1] + G.LAGF * dl[lad[pr]][1]
        else: tv, tl = x[0] + dl[nm][0], x[1] + dl[nm][1]
        clean = (r == o and pr == o); pr = r; c.observe(w, tv, tl); lat = 0.7 * lat + 0.3 * (va / tv)
        if clean and k: latw = 0.7 * latw + 0.3 * (va / tv)
        outj.append(W[0] * tv + W[1] * tl); outc.append(W[0] * x[0] + W[1] * x[1])
        ci = getattr(c, "i", r)
        if conv is None and getattr(c, "cand", None) is None and Jfix[lad[ci]] >= Jfix[best_own] * 0.995: conv = k + 1
    return sum(outj) / sum(outc) - 1, max(Jfix.values()) / Jfix[c0] - 1, conv
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--long", action="store_true"); a = ap.parse_args()
    print(f"# bwa_final_ablate ({'4-trace' if a.long else '1-trace'} episodes); base = {BASE}")
    RES = defaultdict(list)
    for key in sorted(G.CONT):
        jid, rep, v, fam = key
        trs = G.CONT[key] if not a.long else [G.CONT[key][0] + G.CONT[key][1] + G.CONT[key][0] + G.CONT[key][1]]
        for var in VAR:
            for wk in ("eq", "Dhi", "Phi", "fb"):
                xs = [run(var, key, tr, wk) for tr in trs]; g = st.mean(x[0] for x in xs)
                nf = G.NF.get((jid, rep, v, fam, wk), G.NF.get((jid, rep, v, fam, "eq"), 0.0))
                cv = [x[2] for x in xs]
                RES[(var, wk)].append(dict(v=v, fam=fam, jid=jid, gain=g, og=xs[0][1], nf=nf, ok=g >= -max(nf, 0.0005), conv=cv))
    def ret(var, wks): rr = [x["gain"] / x["og"] for wk in wks for x in RES[(var, wk)] if x["og"] > 0.005]; return st.median(rr), st.mean(rr)
    print("\n| variant | retention all (median／mean) | eq | Dhi | fb | fails (eq/Dhi/fb/Phi) | Phi gain median | conv median eq/Dhi | failing cells |")
    print("|--|--|--|--|--|--|--|--|")
    for var in VAR:
        fl = [sum(1 for x in RES[(var, wk)] if not x["ok"]) for wk in ("eq", "Dhi", "fb", "Phi")]
        cvs = []
        for wk in ("eq", "Dhi"):
            c_ = [c for x in RES[(var, wk)] for c in x["conv"] if c]; cvs.append(f"{st.median(c_):.0f}" if c_ else "—")
        bad = sorted({f"{x['v']}|{x['fam']} {wk} {x['gain'] * 100:+.2f}%/nf{x['nf'] * 100:.2f}" for wk in ("eq", "Dhi", "fb", "Phi") for x in RES[(var, wk)] if not x["ok"]})
        r_all = ret(var, ("eq", "Dhi", "fb"))
        print(f"| {var} | {r_all[0]:.2f}／{r_all[1]:.2f} | {ret(var, ('eq',))[0]:.2f} | {ret(var, ('Dhi',))[0]:.2f} | {ret(var, ('fb',))[0]:.2f} | {'/'.join(map(str, fl))} | {st.median(x['gain'] for x in RES[(var, 'Phi')]) * 100:+.2f}% | {cvs[0]}/{cvs[1]} | {'; '.join(bad)} |")
    print("\n== per pair, fb (mean gain over truths): oracle | variants")
    for v, fam in G.PAIRS:
        oa = st.mean(x["og"] for x in RES[("final", "fb")] if x["v"] == v and x["fam"] == fam)
        print(f"   {v}|{fam} oracle {oa * 100:+.1f}%: " + "  ".join(f"{var} {st.mean(x['gain'] for x in RES[(var, 'fb')] if x['v'] == v and x['fam'] == fam) * 100:+.1f}" for var in VAR))
if __name__ == "__main__":
    main()
