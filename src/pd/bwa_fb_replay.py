"""bwa_fb_replay.py -- 0-SU replay of the fb (latency / SLO feedback) weight gap (pd/MEASURE.md "BWA fb 診斷", 2026-12-05).
Truth and harness as bwa_g2c_replay.py (971569 + 971669, ladder (2c) "end" for pmoe, (b) for stream). Diagnosis: with w_v = L_v / SLO
and L_v = alone / T_v, w_v * T_v = 1 / SLO_X for every setting, so the live-weight J the controller climbs is 0.5 + w_l T_l and the
victim term cannot reward protection; the yardstick (G2 / G2b / G2c analysis and this replay) scores fb with the contention-state
weight (1 / (SLO_X T_v,cont), 1), constant over the run, for controllers and fixed rungs alike.
Weight feeds compared (controller rules unchanged unless stated):
  live    : as run on the GPU: w from the latency EMA of every window, wtol 0.25 (reset when w moves > 25 %), J with frozen w
  noreset : live w as the J coefficient every window, never reset on a weight change
  ema     : w from a slow EMA (0.05 per window) of the live w, wtol 0.25
  tol50 / tol100 : live, wtol 0.5 / 1.0
  orig    : w updated only from contention windows (the setting is contention, not the first window after a change); wtol 0.25
  orig_nr : orig, never reset on a weight change (w used as the J coefficient)
usage: python bwa_fb_replay.py [--long]
"""
import argparse, math, statistics as st, sys, os
from collections import defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bwa_g2c_replay as G
from bwa_ctrl import ES41
from bwa_ctrl2 import ES5
class NoReset:
    def _changed(self, w): return self.lastw is None
class ES5n(NoReset, ES5): pass
class ES41n(NoReset, ES41): pass
FEEDS = ["live", "noreset", "ema", "tol50", "tol100", "orig", "orig_nr"]   # + "origw", "origw_nr": orig with a warm start (first weight from the first contention window, as a server that already knows its latency)
def run(scheme, key, tr, feed):
    jid, rep, v, fam = key; F = G.FIX[key]; lad, o = G.ladder("v51L" if scheme == "v51L" else "end", key); n = len(lad)
    c0 = G.FAML[fam][0]; va = G.VAL[v]
    dl = {x: (F[x][0] - F[c0][0], F[x][1] - F[c0][1]) for x in lad}
    sig = max(0.01, st.pstdev([a + b for a, b in tr]) / math.sqrt(2))
    wtol = {"tol50": 0.5, "tol100": 1.0}.get(feed, 0.25)
    kw = dict(sig=sig, eps=G.EPS, wtol=(0.0 if feed in ("noreset", "orig_nr", "origw_nr") else wtol), **G.V51)
    nr = feed in ("noreset", "orig_nr", "origw_nr")
    if scheme == "v51L": c = (ES41n if nr else ES41)(n, **kw)
    else: c = (ES5n if nr else ES5)(n, origin=o, **kw)
    lat = va / 0.35; latw = (va / tr[0][0]) if feed.startswith("origw") else lat; wema = None; pr = o; prev_r = o
    mean_tv0 = st.mean(a for a, _ in tr); wy = (1 / (2 * mean_tv0), 1.0)
    Jfix = {x: wy[0] * F[x][0] + wy[1] * F[x][1] for x in F if x != "pm@64c"}
    outj = []; outc = []; prods = []; resets = 0; lastw = None
    for k, x in enumerate(tr):
        wl = (lat / (2 * va), 1.0)
        if feed == "ema": wema = wl if wema is None else (0.95 * wema[0] + 0.05 * wl[0], 1.0); w = wema
        elif feed.startswith("orig"): w = (latw / (2 * va), 1.0)
        else: w = wl
        if lastw is not None and not nr and abs(w[0] - lastw[0]) > kw["wtol"] * lastw[0]: resets += 1
        if lastw is None or (not nr and abs(w[0] - lastw[0]) > kw["wtol"] * lastw[0]): lastw = w
        r = c.setting(w); nm = lad[r]
        if r != pr: tv = x[0] + (1 - G.LAGF) * dl[nm][0] + G.LAGF * dl[lad[pr]][0]; tl = x[1] + (1 - G.LAGF) * dl[nm][1] + G.LAGF * dl[lad[pr]][1]
        else: tv, tl = x[0] + dl[nm][0], x[1] + dl[nm][1]
        clean_origin = (r == o and pr == o)
        pr = r; c.observe(w, tv, tl); lat = 0.7 * lat + 0.3 * (va / tv)
        if clean_origin or (k == 0 and not feed.startswith("origw")): latw = (0.7 * latw + 0.3 * (va / tv)) if (k or feed.startswith("origw")) else va / tv
        prods.append(w[0] * tv)
        outj.append(wy[0] * tv + wy[1] * tl); outc.append(wy[0] * x[0] + wy[1] * x[1])
    return sum(outj) / sum(outc) - 1, max(Jfix.values()) / Jfix[c0] - 1, resets, st.mean(prods), st.pstdev(prods)
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--long", action="store_true"); a = ap.parse_args()
    print(f"# bwa_fb_replay on 971569 + 971669 ({'4-trace episodes' if a.long else '1-trace episodes'}); ladder (2c) end; yardstick = contention-state fb weight")
    RES = defaultdict(list)
    for key in sorted(G.CONT):
        jid, rep, v, fam = key
        trs = G.CONT[key] if not a.long else [G.CONT[key][0] + G.CONT[key][1] + G.CONT[key][0] + G.CONT[key][1]]
        for sch in ("v51L", "end"):
            for fd in FEEDS:
                xs = [run(sch, key, tr, fd) for tr in trs]
                g = st.mean(x[0] for x in xs); nf = G.NF.get((jid, rep, v, fam, "fb"), G.NF.get((jid, rep, v, fam, "eq"), 0.0))
                RES[(sch, fd, v, fam)].append(dict(gain=g, og=xs[0][1], resets=st.mean(x[2] for x in xs), prod=st.mean(x[3] for x in xs), psd=st.mean(x[4] for x in xs), nf=nf, ok=g >= -max(nf, G.EPS), jid=jid))
    for sch in ("end", "v51L"):
        print(f"\n== {sch}: fb gain (mean of 4 truths) r=retention f=fails ; resets per episode ; w_v*T_v mean")
        print("| pair | oracle | " + " | ".join(FEEDS) + " |"); print("|--|--|" + "--|" * len(FEEDS))
        for v, fam in G.PAIRS:
            oa = st.mean(x["og"] for x in RES[(sch, "live", v, fam)]); cells = []
            for fd in FEEDS:
                xs = RES[(sch, fd, v, fam)]; g = st.mean(x["gain"] for x in xs)
                cells.append(f"{g * 100:+.1f}% r{(g / oa if oa > 0.005 else float('nan')):.2f} f{sum(1 for x in xs if not x['ok'])} rs{st.mean(x['resets'] for x in xs):.1f} p{st.mean(x['prod'] for x in xs):.3f}")
            print(f"| {v}｜{fam} | {oa * 100:+.1f}% | " + " | ".join(cells) + " |")
        for fd in FEEDS:
            xs = [x for k, l in RES.items() if k[0] == sch and k[1] == fd for x in l]
            rr = [x["gain"] / x["og"] for x in xs if x["og"] > 0.005]
            print(f"   {fd:8s}: fb retention median {st.median(rr):.2f} mean {st.mean(rr):.2f}; fails {sum(1 for x in xs if not x['ok'])}/{len(xs)}"
                  + "".join(f"\n            FAIL {k[2]}|{k[3]} ({x['jid']}) {x['gain'] * 100:+.2f}% nf {x['nf'] * 100:.2f}%" for k, l in RES.items() if k[0] == sch and k[1] == fd for x in l if not x["ok"]))
if __name__ == "__main__":
    main()
