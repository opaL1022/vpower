"""ladder_summary.py -- n=1 ladder summary (A4) from the per-job check.txt files written by ladder_score.py / ladder_check.py.
For each SLO family: arm x workload, with % vs mixed4096 (B0 of that workload) and vs the best chunk-size mixed (max of B0, M2048,
M1024 in that family). Prints markdown. usage: python ladder_summary.py  (run from the repo root)"""
import re
SRC = {"a": [("a1_996956", ["B0", "L1", "L3", "L3+S", "L4", "M2048", "GC40"]), ("a2_997141", ["B0+S", "L4+S", "M1024"]), ("y1_997151", ["MUX", "SEMI"])],
       "b": [("b1_997067", ["B0", "B0+S", "L1", "L3", "L3+S", "L4", "M2048", "GC40"]), ("y1_997151", ["L4+S", "M1024", "MUX"]), ("y2_997152", ["SEMI"])],
       "c": [("c1_996989", ["B0", "B0+S", "L1", "L3", "L3+S", "L4", "M2048", "GC40"]), ("y1_997151", ["L4+S", "M1024", "MUX"]), ("y2_997152", ["SEMI"])],
       "d": [("d1_997105", ["B0", "B0+S", "L1", "L2", "L3", "L3+S", "L4", "M2048"]), ("y2_997152", ["L4+S", "M1024", "MUX", "SEMI", "GC40", "L3c"])]}
ORDER = ["B0", "B0+S", "L1", "L2", "L3", "L3+S", "L4", "L4+S", "M2048", "M1024", "MUX", "SEMI", "GC40", "L3c"]


def blocks(f):   # only the first table of each "## ladder score" block (SLO families)
    out = {}; wl = None
    for l in open(f):
        m = re.match(r"## ladder score: workload \((\w)\)", l)
        if m:
            wl = m.group(1); continue
        if l.startswith("###"):
            wl = None
        if wl and l.startswith("| ") and not l.startswith("| arm"):
            c = [x.strip() for x in l.strip().strip("|").split("|")]
            out.setdefault(wl, {})[c[0]] = [re.sub(r" \(.*\)", "", x) for x in c[1:]]
    return out


T, J = {}, {}
for wl, lst in SRC.items():
    for d, labs in lst:
        b = blocks(f"results/lad/{d}/check.txt")[wl]
        for lab in labs:
            T[(wl, lab)] = b[lab]; J[(wl, lab)] = d.split("_")[1]
for wl in "abc":
    T[(wl, "L2")] = T[(wl, "L3")]; J[(wl, "L2")] = "≡L3"


def num(x):
    try:
        return float(x)
    except ValueError:
        return None


for name, i in [("v1 @90", 0), ("v1 @99", 1), ("deadline k=3 @90", 2), ("deadline k=3 @99", 3), ("joint @90", 4), ("joint @99", 5),
                ("Sarathi p99 TBT ≤5·T_iter", 7)]:
    print(f"\n#### {name}（req/s；括號：對 mixed4096／對最佳 chunk mixed）\n\n| 臂 | (a) | (b) | (c) | (d) |\n|--|--|--|--|--|")
    for lab in ORDER:
        row = []
        for wl in "abcd":
            v = T.get((wl, lab))
            if not v:
                row.append("—"); continue
            x = num(v[i]); b0 = num(T[(wl, "B0")][i])
            best = max([num(T[(wl, m)][i]) or 0 for m in ("B0", "M2048", "M1024")])
            row.append(f"{v[i]}（{100 * (x / b0 - 1):+.0f}%／{100 * (x / best - 1):+.0f}%）" if (x is not None and b0 and best and lab != "B0") else v[i])
        print(f"| {lab} | " + " | ".join(row) + " |")
print("\n來源 job（(a)/(b)/(c)/(d)）：" + "；".join(f"{lab} " + "/".join(J.get((wl, lab), "—") for wl in "abcd") for lab in ORDER))
