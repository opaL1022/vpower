#!/usr/bin/env python3
"""mktables.py -- markdown tables for README from pdscore JSON outputs (descriptive glue, no new metrics).
usage: mktables.py screen SCORE.json        (pdscore --json over scr_<wl>_*.jsonl)
       mktables.py grid   SCORE.json        (pdscore --json over grid_<wl>_<arm>_*.jsonl)
Each cell shows rep1/rep2 when both exist (spread = difference between them)."""
import json, re, sys
from collections import defaultdict

mode, fn = sys.argv[1], sys.argv[2]
S = json.load(open(fn))
f0 = lambda x: f"{x:.0f}"; f2 = lambda x: f"{x:.2f}"; f1 = lambda x: f"{x:.1f}"
def cell(v, k, fmt):
    return "/".join(fmt(x[k]) for x in v)
if mode == "screen":
    by = defaultdict(lambda: defaultdict(list))
    for r in S["runs"]:
        m = re.match(r"scr_(\w)_(.+)_r([\d.]+)_rep(\d+)\.jsonl", r["file"])
        by[m.group(2)][float(m.group(3))].append(r)
    print("| arm | rate | att k7.5 | att k10 | out tok/s | TTFT p50/p90 ms | TPOT p50/p90 ms | ITL p50/p99 ms | P99 TBT ms | queue p50 s | integrity |")
    print("|---|--:|---|---|---|---|---|---|---|---|---|")
    order = sorted(by, key=lambda a: -sum(x["attain_k7.5"] for v in by[a].values() for x in v) / max(1, sum(len(v) for v in by[a].values())))
    for arm in order:
        for rate in sorted(by[arm]):
            v = sorted(by[arm][rate], key=lambda x: x["tag"])
            print(f"| {arm} | {rate} | {cell(v,'attain_k7.5',f2)} | {cell(v,'attain_k10',f2)} | {cell(v,'tok_s',f0)} | "
                  f"{cell(v,'ttft_p50_ms',f0)} / {cell(v,'ttft_p90_ms',f0)} | {cell(v,'tpot_p50_ms',f0)} / {cell(v,'tpot_p90_ms',f0)} | "
                  f"{cell(v,'itl_p50_ms',f1)} / {cell(v,'itl_p99_ms',f0)} | {cell(v,'p99_tbt_ms',f0)} | {cell(v,'queue_p50_s',f2)} | "
                  f"{'/'.join(str(x['n_err']+x['n_zero_chunk_reqs']+x['n_cache_hit']+x['n_short']) for x in v)} |")
else:
    by = defaultdict(list)
    for r in S["runs"]:
        by[r["rate"]].append(r)
    print("| rate | n | att k7.5 | att k10 | good tok/s k7.5 | out tok/s | TTFT p50/p90/p99 ms | TPOT p50/p90 ms | ITL p50/p99 ms | P99 TBT ms | queue p50 s | integrity |")
    print("|--:|--:|---|---|---|---|---|---|---|---|---|---|")
    for rate in sorted(by):
        v = sorted(by[rate], key=lambda x: x["tag"])
        print(f"| {rate} | {cell(v,'n_win',str)} | {cell(v,'attain_k7.5',f2)} | {cell(v,'attain_k10',f2)} | {cell(v,'good_tok_s_k7.5',f0)} | {cell(v,'tok_s',f0)} | "
              f"{cell(v,'ttft_p50_ms',f0)} / {cell(v,'ttft_p90_ms',f0)} / {cell(v,'ttft_p99_ms',f0)} | {cell(v,'tpot_p50_ms',f0)} / {cell(v,'tpot_p90_ms',f0)} | "
              f"{cell(v,'itl_p50_ms',f1)} / {cell(v,'itl_p99_ms',f0)} | {cell(v,'p99_tbt_ms',f0)} | {cell(v,'queue_p50_s',f2)} | "
              f"{'/'.join(str(x['n_err']+x['n_zero_chunk_reqs']+x['n_cache_hit']+x['n_short']) for x in v)} |")
    print()
    for tag, out in S["per_rep"].items():
        print(f"- {tag}: " + "; ".join(f"{k} {rel}{v:.3f}" for k, (v, rel) in out.items()))
