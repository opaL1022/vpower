"""Offline check of the self-filling reference table (bwa_tref.FillTable, 12-05 "缺的就補") on a serving run's logs.
usage: tref_fill_replay.py <arm.bwa.jsonl[.gz]> <arm.steplog.jsonl[.gz]> <tref.json> [alpha]
Walks the windows in order. Per window: T from the table as it stands (window_T, same function as the server), THEN, only if
the other side is idle (cont = False and the other side has no items), the table is updated from this window's items.
Reports, for the static table (RefTable) and the filling table side by side:
  - contended windows without T_v / T_l (share)
  - single-side windows: T of the busy side (prediction made before that window's own update; expect ~1)
  - contended windows: T_v / T_l (expect 0.3..1.1)
  - drift: per initial cell, relative change at 25 / 50 / 75 / 100% of the run; number of cells created; estimates used
"""
import gzip
import json
import statistics as S
import sys

from bwa_tref import FillTable, RefTable, window_T


def rd(p):
    f = gzip.open(p, "rt") if p.endswith(".gz") else open(p)
    return [json.loads(ln) for ln in f]


bwa, slog, tf = sys.argv[1:4]
alpha = float(sys.argv[4]) if len(sys.argv) > 4 else 0.2
items = {round(r["t"], 6): r for r in rd(slog)}
W = rd(bwa)
static = RefTable.load(tf); fill = FillTable.load(tf, alpha)
init = fill.snapshot()


def q(v):
    v = sorted(x for x in v if x is not None)
    return dict(n=len(v), p10=round(v[len(v) // 10], 3), med=round(S.median(v), 3), p90=round(v[9 * len(v) // 10], 3)) if v else None


def drift(snap):
    out = {}
    for kind in ("dec", "pre"):
        rel = [abs(snap[kind][k] / v - 1) for k, v in init[kind].items() if k in snap[kind]]
        out[kind] = dict(cells=len(snap[kind]), new=len(snap[kind]) - len(init[kind]),
                         med_abs_change=round(S.median(rel), 4) if rel else None, max_abs_change=round(max(rel), 4) if rel else None)
    return out


acc = {m: dict(cv=[], cl=[], sv=[], sl=[], ncont=0) for m in ("static", "fill")}
marks = {int(len(W) * f): f for f in (0.25, 0.5, 0.75)}; drifts = {}
for k, w in enumerate(W):
    r = items.get(round(w["t"], 6), dict(d=[], l=[]))
    for name, tab in (("static", static), ("fill", fill)):
        wt = window_T(r["d"], r["l"], tab); a = acc[name]
        if w["cont"]:
            a["ncont"] += 1; a["cv"].append(wt["tv"]); a["cl"].append(wt["tl"])
        else:
            if r["d"] and not r["l"]:
                a["sv"].append(wt["tv"])
            if r["l"] and not r["d"]:
                a["sl"].append(wt["tl"])
    if not w["cont"]:                       # the other side is idle: update only the busy side
        if r["d"] and not r["l"]:
            fill.update("dec", r["d"])
        elif r["l"] and not r["d"]:
            fill.update("pre", r["l"])
    if k in marks:
        drifts[marks[k]] = drift(fill.snapshot())
drifts[1.0] = drift(fill.snapshot())
for name, a in acc.items():
    nc = max(1, a["ncont"])
    print(f"{name}: contended {a['ncont']}, without T_v {100 * sum(1 for x in a['cv'] if x is None) / nc:.1f}%, "
          f"without T_l {100 * sum(1 for x in a['cl'] if x is None) / nc:.1f}%")
    print(f"   single-side: T_v {q(a['sv'])}  T_l {q(a['sl'])}")
    print(f"   contended:   T_v {q(a['cv'])}  T_l {q(a['cl'])}")
print(f"fill: estimates used {fill.n_est}, cell updates {fill.n_upd}, cells created {fill.n_new}, alpha {alpha}")
for f in sorted(drifts):
    print(f"drift at {int(f * 100)}%: {drifts[f]}")
fin = fill.snapshot()
print("final decode cells (bs: ms, initial):", {k: (v, init['dec'].get(k)) for k, v in list(fin['dec'].items())[:40]})
print("final prefill cells (ntok: ms, initial):", {k: (v, init['pre'].get(k)) for k, v in fin['pre'].items()})
