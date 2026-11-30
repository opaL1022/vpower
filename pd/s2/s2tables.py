#!/usr/bin/env python3
"""s2tables.py -- stage-2 (art) copy of s1tables.py with the s2 file prefix: score every (workload, arm, rep) with pdscore.py (SCOREBOARD v1, frozen) using the
best-baseline solo of that workload, then print per-rate tables and the comparison (% vs baseline, positive = better).
usage: s2tables.py <data-dir> <wk> <baseline-arm> <arm2,arm3,...> <solo-glob>   (run on mini or on the local copy)
"""
import glob, json, os, subprocess, sys

d, wk, base, others, solo = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4].split(","), sys.argv[5]
here = os.path.dirname(os.path.abspath(__file__))
if not os.path.exists(os.path.join(here, "pdscore.py")):  # local repo layout: pd/s2/ next to pd/pdscore.py
    here = os.path.dirname(here)
solos = sorted(glob.glob(os.path.join(d, solo)))
res = {}
for arm in [base] + others:
    runs = sorted(glob.glob(os.path.join(d, f"s2grid_{wk}_{arm}_r*_rep*.jsonl")))
    if not runs:
        continue
    out = os.path.join(d, f"s2score_{wk}_{arm}.json")
    subprocess.run([sys.executable, os.path.join(here, "pdscore.py"), "--quiet", "--solo", *solos, "--runs", *runs, "--json", out], check=True)
    res[arm] = json.load(open(out))

KEYS = [("goodput_q90_k7.5", "goodput v1 tight @90%"), ("goodput_q99_k7.5", "goodput v1 tight @99%"),
        ("goodput_q90_k10", "goodput loose @90%"), ("capacity_m5", "P99 TBT 容量 m=5"), ("capacity_m25", "P99 TBT 容量 m=25")]
print(f"solo ({os.path.basename(solos[0]) if solos else '-'} ...):", {L: {k: round(v, 2) for k, v in x.items()} for L, x in next(iter(res.values()))["solo"].items()})
for arm, s in res.items():
    print(f"\n### ({wk}) {arm}")
    print("| rate | rep | n | att k7.5 | att k10 | good tok/s k7.5 | out tok/s | TTFT p50/p90/p99 ms | TPOT p50/p90 ms | ITL p50/p99 ms | P99 TBT ms | queue p50 s | integrity |")
    print("|--:|--|--:|--:|--:|--:|--:|--|--|--|--:|--:|--|")
    for r in sorted(s["runs"], key=lambda r: (r["rate"], r["tag"])):
        print(f"| {r['rate']} | {r['tag']} | {r['n_win']} | {r['attain_k7.5']:.2f} | {r['attain_k10']:.2f} | {r['good_tok_s_k7.5']:.0f} | {r['tok_s']:.0f} | "
              f"{r['ttft_p50_ms']:.0f}/{r['ttft_p90_ms']:.0f}/{r['ttft_p99_ms']:.0f} | {r['tpot_p50_ms']:.0f}/{r['tpot_p90_ms']:.0f} | "
              f"{r['itl_p50_ms']:.1f}/{r['itl_p99_ms']:.0f} | {r['p99_tbt_ms']:.0f} | {r['queue_p50_s']:.2f} | "
              f"{r['n_err']}/{r['n_zero_chunk_reqs']}/{r['n_cache_hit']}/{r['n_short']} |")
    for tag, o in sorted(s["per_rep"].items()):
        print(f"- {tag}: " + "; ".join(f"{k} {rel}{v:.3f}" for k, (v, rel) in o.items()))


def fmt(v, rel):
    return f"{'' if rel in ('=',) else rel}{v:.3f}"


print(f"\n### ({wk}) 比較（相對 {base}，正值＝較好；每格 rep1 / rep2）")
print("| 指標 | " + " | ".join(res) + " | " + " | ".join(f"{a} vs base" for a in res if a != base) + " |")
print("|--|" + "--|" * (2 * len(res) - 1))
for k, name in KEYS:
    cells, rels = [], []
    for arm, s in res.items():
        cells.append(" / ".join(fmt(*s["per_rep"][t][k]) for t in sorted(s["per_rep"])))
    for arm, s in res.items():
        if arm == base:
            continue
        pcs = []
        for t in sorted(s["per_rep"]):
            if t not in res[base]["per_rep"]:
                continue
            (v, r), (bv, br) = s["per_rep"][t][k], res[base]["per_rep"][t][k]
            if r == "<" and br == "<":
                pcs.append("兩者皆不可達")
            elif br == "<":
                pcs.append("base 不可達")
            elif r == "<":
                pcs.append("不可達")
            else:
                q = "≥" if r == ">=" else ""
                q = "≤" if br == ">=" and r != ">=" else q
                pcs.append(f"{q}{100 * (v / bv - 1):+.1f}%")
        rels.append(" / ".join(pcs))
    print(f"| {name} | " + " | ".join(cells) + " | " + " | ".join(rels) + " |")
