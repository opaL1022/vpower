"""x3_srv_cmp.py -- smoke comparison of serving arms: token identity of generated_texts (warm, solo, r<rate>) between
pairs of arms, and TPOT / TTFT medians.  usage: python x3_srv_cmp.py <dir> <armA> <armB> [<armA_r2>]"""
import json, os, sys
d = sys.argv[1]; arms = sys.argv[2:]
phases = sorted({f.split(".")[1] for f in os.listdir(d) if f.startswith(arms[0] + ".") and f.endswith(".json") and f.count(".") == 2 and "server_info" not in f})
def load(a, ph):
    p = os.path.join(d, f"{a}.{ph}.json")
    return json.load(open(p)) if os.path.exists(p) else None
for ph in phases:
    J = {a: load(a, ph) for a in arms}
    for a in arms:
        j = J[a]
        if j: print(f"{ph:5s} {a:24s} done={j.get('completed')} tpot_p50={j.get('median_tpot_ms', 0):.2f}ms ttft_p50={j.get('median_ttft_ms', 0):.1f}ms out_tok/s={j.get('output_throughput', 0):.0f}")
    for i in range(len(arms)):
        for k in range(i + 1, len(arms)):
            A, B = J[arms[i]], J[arms[k]]
            if not A or not B or "generated_texts" not in A or "generated_texts" not in B: continue
            ta, tb = A["generated_texts"], B["generated_texts"]
            same = sum(1 for x, y in zip(ta, tb) if x == y)
            print(f"{ph:5s} identical {arms[i]} vs {arms[k]}: {same}/{min(len(ta), len(tb))}")
