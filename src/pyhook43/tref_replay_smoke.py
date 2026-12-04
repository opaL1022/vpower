"""Offline replay of a smoke's controller windows with a (new) reference table, using the same bwa_tref.window_T as the server.
usage: tref_replay_smoke.py <arm.bwa.jsonl> <arm.steplog.jsonl> <tref.json> <ctrl_dir (src/pd)>
Joins every window of the bwa log (all windows, incl. those without completions) with its step-log items (same t), then reports
  - contended windows (both sides busy): share without T_l / T_v (and why: no items, below min busy, all out of table)
  - single-side windows: T_v / T_l distribution (expect ~1)
  - contended windows: T_v / T_l distribution (expect 0.3..1.1)
  - ES8n (the smoke's controller: v5.1 + jump 1.2 + seq + hk 6, C2, abort B0, eps 0.0005, sig 0.02, ladder / origin as in the
    smoke, eq weights) driven by the replayed T: which rungs it would choose. Reference only: replayed T does not react to rungs.
"""
import collections
import json
import statistics as S
import sys

from bwa_tref import RefTable, window_T

bwa, slog, tf, cdir = sys.argv[1:5]
sys.path.insert(0, cdir)
from bwa_ctrl import VERSIONS   # noqa: E402
from bwa_ctrl5 import ES8       # noqa: E402

LADDER = ["part", "pmoe", "pm85", "pm70", "pm55", "pm40", "pm@40"]
ORIGIN = 1
ref = RefTable.load(tf)
items = {}
for ln in open(slog):
    r = json.loads(ln)
    items[round(r["t"], 6)] = r
W = [json.loads(ln) for ln in open(bwa)]


class ES8n(ES8):
    def _changed(self, w): return self.lastw is None


vfin = dict(VERSIONS.get("v5.1", VERSIONS["v5+lag"])); vfin.update(jump=1.2, seq=True, hk=6.0)
ctrl = ES8n(len(LADDER), origin=ORIGIN, sig=0.02, eps=0.0005, wtol=0.0, jlow=True, abort="B0", **vfin)
rung = ctrl.setting((1.0, 1.0))


def q(v):
    v = sorted(x for x in v if x is not None)
    return dict(n=len(v), p10=round(v[len(v) // 10], 3), med=round(S.median(v), 3), p90=round(v[9 * len(v) // 10], 3)) if v else None


why = collections.Counter(); cont_tv, cont_tl, solo_tv, solo_tl = [], [], [], []
ncont = 0; nobs = 0; rungs = collections.Counter(); changes = []
for k, w in enumerate(W):
    r = items.get(round(w["t"], 6), dict(d=[], l=[]))
    wt = window_T(r["d"], r["l"], ref)
    if w["cont"]:
        ncont += 1
        cont_tv.append(wt["tv"]); cont_tl.append(wt["tl"])
        if wt["tl"] is None:
            why["no_Tl:" + ("no items" if not r["l"] else "all out of table" if wt["up"] == 0 and wt["miss_p"] else "busy < min")] += 1
        if wt["tv"] is None:
            why["no_Tv:" + ("no items" if not r["d"] else "all out of table" if wt["ud"] == 0 and wt["miss_d"] else "busy < min")] += 1
        if wt["tv"] is not None and wt["tl"] is not None:
            ctrl.observe((1.0, 1.0), wt["tv"], wt["tl"]); nobs += 1
            nxt = ctrl.setting((1.0, 1.0))
            if nxt != rung:
                changes.append((k, LADDER[rung], LADDER[nxt])); rung = nxt
    else:
        solo_tv.append(wt["tv"]); solo_tl.append(wt["tl"])
    rungs[LADDER[rung]] += 1
print(f"windows {len(W)} contended {ncont} observed {nobs}")
print(f"contended without T_l: {sum(1 for x in cont_tl if x is None)} ({100 * sum(1 for x in cont_tl if x is None) / max(1, ncont):.1f}%), "
      f"without T_v: {sum(1 for x in cont_tv if x is None)} ({100 * sum(1 for x in cont_tv if x is None) / max(1, ncont):.1f}%); why {dict(why)}")
print(f"single-side windows: T_v {q(solo_tv)} T_l {q(solo_tl)}")
print(f"contended windows:   T_v {q(cont_tv)} T_l {q(cont_tl)}")
print(f"ES8 replay (reference only): rungs {dict(rungs)}, {len(changes)} changes, first {changes[:12]}")
