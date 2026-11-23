#!/usr/bin/env python3
"""pdrank.py -- rank screening arms (scr_<wl>_<arm>_r<rate>_rep<k>.jsonl) using pdscore's per-run metrics.
Ranking key per workload: attainment at k=7.5 (SCOREBOARD v1 definition, provisional solo thresholds given by
--solo), averaged over the screening rates and reps; ties broken by good tok/s.  Also prints P99 TBT and queue p50
so the TBT-capacity winner can be picked separately (SCOREBOARD's two metrics may prefer different arms).
usage: pdrank.py --solo SOLO... --wl a --files data/scr_a_*.jsonl
"""
import argparse, json, re, subprocess, sys, os, tempfile
from collections import defaultdict

ap = argparse.ArgumentParser()
ap.add_argument("--solo", nargs="+", required=True)
ap.add_argument("--files", nargs="+", required=True)
a = ap.parse_args()
fd, tmp = tempfile.mkstemp(suffix=".json"); os.close(fd)
subprocess.run([sys.executable, os.path.join(os.path.dirname(__file__), "pdscore.py"), "--solo", *a.solo, "--runs", *a.files,
                "--json", tmp, "--quiet"], check=True)
S = json.load(open(tmp)); os.unlink(tmp)
print("solo:", {L: {k: round(v, 2) for k, v in d.items()} for L, d in S["solo"].items()})
arms = defaultdict(lambda: defaultdict(list))
for r in S["runs"]:
    m = re.match(r"scr_(\w)_(.+)_r([\d.]+)_rep(\d+)\.jsonl", r["file"])
    arm, rate = m.group(2), float(m.group(3))
    arms[arm][rate].append(r)
rows = []
for arm, by in arms.items():
    att = [x["attain_k7.5"] for v in by.values() for x in v]
    good = [x["good_tok_s_k7.5"] for v in by.values() for x in v]
    rows.append((sum(att) / len(att), sum(good) / len(good), arm, by))
rows.sort(key=lambda t: (-t[0], -t[1]))
for att, good, arm, by in rows:
    cells = []
    for rate in sorted(by):
        v = by[rate]
        f = lambda k, fmt: "/".join(format(x[k], fmt) for x in v)
        cells.append(f"r{rate}: att7.5 {f('attain_k7.5','.2f')} att10 {f('attain_k10','.2f')} tok/s {f('tok_s','.0f')} "
                     f"TTFT90 {f('ttft_p90_ms','.0f')} TPOT90 {f('tpot_p90_ms','.0f')} P99TBT {f('p99_tbt_ms','.0f')} q50 {f('queue_p50_s','.2f')} "
                     f"int {'/'.join(str(x['n_err']+x['n_zero_chunk_reqs']+x['n_cache_hit']+x['n_short']) for x in v)}")
    print(f"{arm:24s} mean att7.5 {att:.3f}  good7.5 {good:6.1f} | " + " | ".join(cells))
