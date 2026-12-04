"""bwa_fb_jump_replay.py -- 0-SU follow-up of bwa_fb_replay.py: jump threshold (a parameter of v5.1, default 3.0) x weight feed
(orig, orig_nr) on the (2c) ladder; fb, eq, Dhi retention and lower bound (pd/MEASURE.md "BWA fb 診斷"). usage: python bwa_fb_jump_replay.py [--long]"""
import argparse, statistics as st, sys, os
from collections import defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bwa_g2c_replay as G, bwa_fb_replay as FB
ap = argparse.ArgumentParser(); ap.add_argument("--long", action="store_true"); a = ap.parse_args()
J0 = dict(G.V51)
print(f"# jump threshold x feed, ladder (2c) end ({'4-trace' if a.long else '1-trace'} episodes)")
for jt in (3.0, 2.0, 1.5, 1.2):
    G.V51["jump"] = jt; FB.G.V51["jump"] = jt
    rows = defaultdict(list)
    for key in sorted(G.CONT):
        jid, rep, v, fam = key
        trs = G.CONT[key] if not a.long else [G.CONT[key][0] + G.CONT[key][1] + G.CONT[key][0] + G.CONT[key][1]]
        for fd in ("live", "orig", "orig_nr", "origw", "origw_nr"):
            xs = [FB.run("end", key, tr, fd) for tr in trs]; g = st.mean(x[0] for x in xs)
            nf = G.NF.get((jid, rep, v, fam, "fb"), G.NF.get((jid, rep, v, fam, "eq"), 0.0))
            rows[("fb", fd)].append((v, fam, g, xs[0][1], g >= -max(nf, G.EPS)))
        for wk in ("eq", "Dhi"):
            xs = [G.run("end", key, tr, wk) for tr in trs]; g = st.mean(x[0] for x in xs)
            nf = G.NF.get((jid, rep, v, fam, wk), 0.0)
            rows[(wk, "-")].append((v, fam, g, xs[0][1], g >= -max(nf, G.EPS)))
    for k in sorted(rows):
        R = rows[k]; rr = [g / o for _, _, g, o, _ in R if o > 0.005]
        per = "  ".join(f"{v[:4]}|{f[:4]} {st.mean(g for vv, ff, g, _, _ in R if vv == v and ff == f) * 100:+.1f}" for v, f in G.PAIRS)
        print(f"jump {jt}: {k[0]:3s} {k[1]:7s} retention median {st.median(rr):.2f} mean {st.mean(rr):.2f} fails {sum(1 for x in R if not x[4])}/{len(R)} | {per}")
G.V51.update(J0)
