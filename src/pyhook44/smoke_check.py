"""G3 v2 smoke check (pyhook44): one arm's bwa.jsonl + steplog (+ tref.json) -> the smoke pass items.
usage: smoke_check.py <arm.bwa.jsonl> <arm.steplog.jsonl> <tref.json> [label]
  1. T_v denominator: in contended windows with yield (yms > 0), logged T_v x (bd + yms) vs the reference sum of the window's
     decode items (FillTable lookup on the initial table); ratio ~1 means the yield gap is in the denominator (ratio vs bd alone
     shown too).
     NOTE (12-05): item 1 only re-derives the formula of sitecustomize (it is ~1 by construction); the real check is 2b.
  2. yield time vs clock: yms <= window length in every window; share of contended windows with yield; total yield seconds.
  2b. INVARIANT: decode busy and idle yield are disjoint wall intervals -> sum(bd + yms) / sum(dt) <= 1 (+ tolerance) per rung,
     split into contended windows with / without yield and by thirds of the run (phase); smoke 972328 failed it (1.16-1.37).
  3. weights: w over time (quartiles of each component; zero / one-request floor).
  4. controller: rung dwell and number of changes; probes into the Y side vs the victim side.
  5. T by rung: mean T_v / T_l of contended windows per rung.
"""
import collections
import json
import statistics as S
import sys

from bwa_tref import FillTable

bwa, slog, tf = sys.argv[1:4]; lab = sys.argv[4] if len(sys.argv) > 4 else ""
W = [json.loads(x) for x in open(bwa)]
SL = {round(json.loads(x)["t"], 6): json.loads(x) for x in open(slog)}
ref = FillTable.load(tf)


def q(v):
    v = sorted(v)
    return (round(v[len(v) // 4], 3), round(S.median(v), 3), round(v[3 * len(v) // 4], 3)) if v else None


r_with, r_bd, ywin, over = [], [], 0, 0
ncont = 0
for w in W:
    if w.get("yms", 0) > w["dt"] * 1e3 + 1:
        over += 1
    if not w["cont"]:
        continue
    ncont += 1
    if w.get("yms", 0) > 0:
        ywin += 1
        s = SL.get(round(w["t"], 6))
        if s and w.get("Tv1") and w["bd"] > 0:
            rs = sum(ref.dec(b) or 0 for b, _ in s["d"])
            if rs > 0:
                r_with.append(w["Tv1"] * (w["bd"] + w["yms"]) / rs); r_bd.append(w["Tv1"] * w["bd"] / rs)
print(f"[{lab}] windows {len(W)}, contended {ncont}, contended with yield {ywin}, total yield {sum(w.get('yms', 0) for w in W) / 1e3:.2f} s, "
      f"windows with yield > window length: {over}")
print(f"[{lab}] T_v x (bd+yield) / refsum: {q(r_with)}   T_v x bd / refsum: {q(r_bd)}   (1 = that denominator)")
agg = collections.defaultdict(lambda: [0, 0.0, 0.0, 0.0])
tA, tB = W[0]["t"], W[-1]["t"]
for w in W:
    if not w["cont"]:
        continue
    ph = min(2, int(3 * (w["t"] - tA) / max(1e-9, tB - tA)))
    for k in ((w["rung"], "y" if w.get("yms", 0) > 0 else "n"), ("ph%d" % ph, "y" if w.get("yms", 0) > 0 else "n")):
        g = agg[k]; g[0] += 1; g[1] += w["bd"]; g[2] += w.get("yms", 0); g[3] += w["dt"] * 1e3
worst = 0.0
for k, g in sorted(agg.items()):
    if g[0] >= 10:
        r = (g[1] + g[2]) / g[3]; worst = max(worst, r)
        print(f"[{lab}]   invariant {k[0]:6s} {'yield' if k[1] == 'y' else 'noyld'}: n {g[0]}, bd/dt {g[1] / g[3]:.2f}, (bd+yield)/dt {r:.2f}")
print(f"[{lab}] INVARIANT sum(bd+yield)/sum(dt) worst {worst:.2f} -> {'PASS' if worst <= 1.05 else 'FAIL'} (tolerance 1.05)")
wv = [w["w"] for w in W if w.get("tv") is not None]
print(f"[{lab}] weights over observed windows: w_v {q([a for a, _ in wv])}, w_l {q([b for _, b in wv])}, first {wv[0] if wv else None}, last {wv[-1] if wv else None}")
rung = collections.Counter(w["rung"] for w in W); ch = sum(1 for a, b in zip(W, W[1:]) if a["rung"] != b["rung"])
print(f"[{lab}] rungs {dict(rung)}, changes {ch}")
by = collections.defaultdict(list)
for w in W:
    if w.get("tv") is not None and w.get("tl") is not None:
        by[w["rung"]].append(w)
for k, v in by.items():
    print(f"[{lab}]   {k}: n {len(v)}, T_v {S.mean(x['tv'] for x in v):.3f}, T_l {S.mean(x['tl'] for x in v):.3f}, "
          f"yield ms/window {S.mean(x.get('yms', 0) for x in v):.2f}")
print(f"[{lab}] B last {W[-1].get('B')}, nttft windows {sum(1 for w in W if w.get('nttft'))}")
