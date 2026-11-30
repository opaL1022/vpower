#!/usr/bin/env python3
"""s2scr.py <data-dir> <wk> <solo-glob> <rate_lo> <rate_hi> -- stage-2 baseline screening table (stage-0 format) and the
PD_PARAMS_s2.md section-4 selection (goodput-best; P99-TBT-capacity-best at m=25)."""
import glob, json, os, re, subprocess, sys, tempfile
from collections import defaultdict

d, wk, solo, rlo, rhi = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), float(sys.argv[5])
here = os.path.dirname(os.path.abspath(__file__))
if not os.path.exists(os.path.join(here, "pdscore.py")):
    here = os.path.dirname(here)
solos = sorted(glob.glob(os.path.join(d, solo)))
arms = defaultdict(list)
for fn in sorted(glob.glob(os.path.join(d, f"s2scr_{wk}_*_rep*.jsonl"))):
    if "footer" not in open(fn).read().splitlines()[-1]:
        continue
    arm = re.match(rf"s2scr_{wk}_(.+)_r[\d.]+_rep\d+\.jsonl", os.path.basename(fn)).group(1)
    arms[arm].append(fn)
res = {}
for arm, fns in arms.items():
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as t:
        out = t.name
    subprocess.run([sys.executable, os.path.join(here, "pdscore.py"), "--quiet", "--solo", *solos, "--runs", *fns, "--json", out], check=True)
    res[arm] = json.load(open(out)); os.unlink(out)
first = next(iter(res.values()))
print(f"solo: {first['solo']}  T_iter: {first.get('t_iter_ms', '?')}")
print("| arm | rate | att k7.5 | att k10 | out tok/s | TTFT p50 / p90 ms | TPOT p50 / p90 ms | ITL p50 / p99 ms | P99 TBT ms | queue p50 s | integrity |")
print("|---|--:|---|---|---|---|---|---|---|---|---|")
def cell(rs, f):
    return "/".join(f(r) for r in rs)
summ = {}
for arm, s in res.items():
    by = defaultdict(list)
    for r in sorted(s["runs"], key=lambda r: r["tag"]):
        by[r["rate"]].append(r)
    for rate in sorted(by):
        rs = by[rate]
        print(f"| {arm} | {rate} | {cell(rs, lambda r: format(r['attain_k7.5'], '.2f'))} | "
              f"{cell(rs, lambda r: format(r['attain_k10'], '.2f'))} | {cell(rs, lambda r: format(r['tok_s'], '.0f'))} | "
              f"{cell(rs, lambda r: format(r['ttft_p50_ms'], '.0f'))} / {cell(rs, lambda r: format(r['ttft_p90_ms'], '.0f'))} | "
              f"{cell(rs, lambda r: format(r['tpot_p50_ms'], '.0f'))} / {cell(rs, lambda r: format(r['tpot_p90_ms'], '.0f'))} | "
              f"{cell(rs, lambda r: format(r['itl_p50_ms'], '.1f'))} / {cell(rs, lambda r: format(r['itl_p99_ms'], '.0f'))} | "
              f"{cell(rs, lambda r: format(r['p99_tbt_ms'], '.0f'))} | {cell(rs, lambda r: format(r['queue_p50_s'], '.2f'))} | "
              f"{cell(rs, lambda r: str(r['n_err'] + r['n_zero_chunk_reqs'] + r['n_cache_hit'] + r['n_short']))} |")
    m = lambda rate, k: sum(r[k] for r in by.get(rate, [])) / max(1, len(by.get(rate, [])))
    summ[arm] = dict(att_hi=m(rhi, "attain_k7.5"), att_lo=m(rlo, "attain_k7.5"), tok_hi=m(rhi, "tok_s"),
                     tbt_lo=max([r["p99_tbt_ms"] for r in by.get(rlo, [])] or [1e9]), q_lo=max([r["queue_p50_s"] for r in by.get(rlo, [])] or [1e9]),
                     n=len(by.get(rhi, [])) + len(by.get(rlo, [])))
# selection (PD_PARAMS_s2.md section 4)
key = lambda a: (summ[a]["att_hi"], summ[a]["att_lo"], summ[a]["tok_hi"])
cands = [a for a in summ if summ[a]["n"] >= 2]
best = max(cands, key=key)
print("\nranking (att@hi, att@lo, tok/s@hi):")
for a in sorted(cands, key=key, reverse=True):
    print(f"  {a}: {summ[a]['att_hi']:.3f} {summ[a]['att_lo']:.3f} {summ[a]['tok_hi']:.0f}  P99TBT@lo {summ[a]['tbt_lo']:.0f} q@lo {summ[a]['q_lo']:.2f}")
print(f"goodput-best: {best}")
