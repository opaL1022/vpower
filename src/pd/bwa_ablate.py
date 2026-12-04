"""bwa_ablate.py -- ablation of the v4.2 controller rules (user decision 2026-12-05). usage: python bwa_ablate.py [--seeds 10]

Core (never removed): objective J, start at contention and accept only uphill moves, double the step when inconclusive, conservative
budget (bmode="capped"). Arms: full v4.2e, full minus one of {cool, lossmem, jump, lag, backoff, gate, bdir}, and core only.
eps = 0.0005 everywhere (the v4.2e G2 setting).

Criterion per arm (user, 2026-12-05): lower bound kept under the NEW criterion (every cell, every seed: gain >= -max(nf, eps)) and
retention median within 0.02 of full -> the rule is cut.
  synthetic (45 cells x seeds, 400 and 2000 windows, iid sigma 0.02): nf of a cell = 2 sqrt(2) sigma_J / sqrt(windows) / J_cont,
    sigma_J = sigma sqrt(w_v^2 + w_l^2) averaged over the trajectory (the GPU definition with se_ctrl = se_cont);
  trace-driven gpu_like on 970963 (bwa_v42_replay.tracedriven: real drift, 0.3-window lag after a rung change, GPU fb start):
    nf = the 970963 noise floor of the same cell and rep (v41 rows of its ybw_an.txt), prediction = mean over its 2 traces.
Retention = gain / oracle gain over cells with oracle gain > 1 % (synthetic) / > 1 % (trace).
"""
import argparse, math, random, re, statistics as st, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bwa_es_replay as E
import bwa_v42_replay as V
from bwa_ctrl import ES41

EPS = 0.0005
FULL = dict(bmode="capped", jump=3.0, cool=True, lag=True, lossmem=True, backoff=True, gate=True, bdir=True)
ARMS = {"full": FULL}
for k, off in (("cool", False), ("lossmem", False), ("jump", None), ("lag", False), ("backoff", False), ("gate", False), ("bdir", False)):
    d = dict(FULL); d[k] = off; ARMS[f"-{k}"] = d
V5 = dict(FULL, cool=False, lag=False, bdir=False)                       # full minus the rules cut in the single-removal pass
ARMS["v5"] = V5
for k, off in (("lossmem", False), ("jump", None), ("backoff", False), ("gate", False)):
    d = dict(V5); d[k] = off; ARMS[f"v5-{k}"] = d
ARMS["v5+lag"] = dict(V5, lag=True)
# coordinator 12-05 (replay only): A = Rprop step (replaces step doubling + backoff), B = sequential test (replaces fixed P),
# both with the controller's own online sigma.
ARMS["v5+sig"] = dict(V5, sig_online=True)
ARMS["v5+A"] = dict(V5, rprop=True, backoff=False, sig_online=True)
ARMS["v5+B"] = dict(V5, seq=True, sig_online=True)
ARMS["v5+A+B"] = dict(V5, rprop=True, backoff=False, seq=True, sig_online=True)
ARMS["core"] = dict(bmode="capped", jump=None, cool=False, lag=False, lossmem=False, backoff=False, gate=False, bdir=False)


CONV = []; DEC = []


def synthetic(opts, nw, seeds, sig=0.02):
    TB = {}
    for d in ("yk11_970667", "yk12_970823"):
        for (v, fam), pts in E.tables(f"{V.R0}/{d}").items(): TB[(f"{v} [{d}]", fam)] = pts
    viol = []; rets = []; worst = (9, None)
    for (v, fam), pts in sorted(TB.items()):
        if len(pts) < 3: continue
        T = E.Truth(pts, fam); n = len(T.ladder)
        for tk in ("eq", "Dhi", "Phi", "sw50", "sw200"):
            wt = E.traj(tk, nw)
            Jr = [sum(E.J(w, T.at(j)) for w in wt) for j in range(n)]; Jc = Jr[0]; og = max(Jr) / Jc - 1
            sj = st.mean(sig * math.hypot(*w) for w in wt)
            nf = 2 * math.sqrt(2) * sj / math.sqrt(nw) / (Jc / nw)
            g = []; orc = max(range(n), key=lambda j: Jr[j])
            for s in range(seeds):
                rng = random.Random(s); c = ES41(n, sig=sig, eps=EPS, **opts); o = []; conv = None
                for k, w in enumerate(wt):
                    r = c.setting(w); o.append(E.J(w, T.at(r)))
                    c.observe(w, T.at(r)[0] + rng.gauss(0, sig), T.at(r)[1] + rng.gauss(0, sig))
                    if conv is None and c.i == orc and c.cand is None: conv = k + 1
                g.append(sum(o) / Jc - 1); DEC.extend(c.decide_w)
                if tk in ("eq", "Dhi", "Phi") and og > 0.01: CONV.append(conv if conv is not None else nw)
            if min(g) < -max(nf, EPS): viol.append((round(min(g) * 100, 2), round(nf * 100, 2), v, fam, tk))
            if min(g) < worst[0]: worst = (min(g), f"{v}|{fam} {tk}")
            if og > 0.01: rets.append(st.median(g) / og)
    return dict(viol=viol, ret=st.median(rets), worst=f"{worst[0] * 100:+.2f}% {worst[1]}")


def trace(opts):
    old = dict(V.VAR); V.VAR["_abl"] = opts
    try:
        rows, fails, t = V.nfcheck("_abl", gpu_like=True, eps=EPS)
    finally:
        V.VAR.clear(); V.VAR.update(old)
    fails = [r for r in rows if r[0] < -max(r[1], EPS * 100)]
    rets = [x[0] / x[1] for x in t["res"] if x[1] > 0.01]
    return dict(viol=[(round(r[0], 2), r[1], r[3]) for r in fails], ret=st.median(rets))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, default=10); ap.add_argument("--arms", default=",".join(ARMS))
    a = ap.parse_args()
    print(f"# bwa_ablate: eps {EPS}; criterion gain >= -max(nf, eps) in every cell/seed; cut if bound kept and retention drop < 0.02 vs full")
    base = None
    for arm in a.arms.split(","):
        o = ARMS[arm]; CONV.clear(); DEC.clear(); s4 = synthetic(o, 400, a.seeds)
        conv = (st.mean(CONV), st.median(CONV), sum(1 for x in CONV if x >= 400)) if CONV else (0, 0, 0); dec = st.mean(DEC) if DEC else 0
        s20 = synthetic(o, 2000, a.seeds); tr = trace(o)
        if arm == "full": base = (s4["ret"], s20["ret"], tr["ret"])
        d = (s4["ret"] - base[0], s20["ret"] - base[1], tr["ret"] - base[2]) if base else (0, 0, 0)
        bound = not (s4["viol"] or s20["viol"] or tr["viol"])
        cut = bound and min(d) > -0.02
        print(f"== {arm:9s} syn400: viol {len(s4['viol'])} ret {s4['ret']:.3f} ({d[0]:+.3f}) worst {s4['worst']} | "
              f"syn2000: viol {len(s20['viol'])} ret {s20['ret']:.3f} ({d[1]:+.3f}) worst {s20['worst']} | "
              f"trace: viol {len(tr['viol'])} ret {tr['ret']:.3f} ({d[2]:+.3f}) -> bound {'kept' if bound else 'BROKEN'}"
              + ("" if arm == "full" else f", {'CUT' if cut else 'keep'}")
              + f"\n            syn400 convergence to the oracle rung (constant-weight cells with oracle > 1 %): mean {conv[0]:.1f} windows, median {conv[1]:.0f}, never {conv[2]}; "
                f"windows per probe decision {dec:.2f}", flush=True)
        for x in (s4["viol"] + s20["viol"])[:6]: print(f"      synthetic violation: gain {x[0]:+.2f}% nf {x[1]:.2f}% {x[2]}|{x[3]} {x[4]}")
        for x in tr["viol"][:6]: print(f"      trace violation: gain {x[0]:+.2f}% nf {x[1]:.2f}% {x[2]}")


if __name__ == "__main__":
    main()
