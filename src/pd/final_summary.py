"""final_summary.py -- FINAL-round summary: per workload, v1 tight goodput (req/s and good tok/s = goodput x output
length) and % vs mixed4096, the winner of every SLO family row (from scenarios_table output), and the share of PD
prefill batches formed in chunk mode (from <arm>.adapt.csv). usage: python3 final_summary.py"""
import csv, glob, os, re, subprocess, sys
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
from scen_defs import SCEN
R = "/home/<user>/Documents/vpower/results/a0/"
OL = dict(a=256, b=512, c=256, d=256)
tab = subprocess.run([sys.executable, os.path.join(here, "scenarios_table.py")], capture_output=True, text=True).stdout
print("| 負載 | 臂 | v1 @90% req/s | good tok/s | vs mixed4096 | v1 @99% req/s | vs mixed4096 |")
print("|--|--|--:|--:|--:|--:|--:|")
winners = {}
def _key(wl):
    for k2 in (f"F3_{wl}_poisson", f"F2_{wl}_poisson"):
        if k2 in SCEN and os.path.exists(f"{R}scen_{k2}.md"): return k2
    return f"F_{wl}_poisson"
for wl in "abcd":
    key = _key(wl)
    if key not in SCEN: continue
    sec = tab.split(SCEN[key]["label"])[1].split("\n### ")[0]
    rows = {}
    head = None
    for ln in sec.splitlines():
        c = [x.strip() for x in ln.strip().strip("|").split("|")]
        if c and c[0] == "SLO family": head = c
        elif head and len(c) == len(head) and not c[0].startswith("--"):
            rows[c[0]] = dict(zip(head, c))
    if head is None:
        print(f"| ({wl}) | (not scored yet) | | | | | |"); continue
    arms = head[1:-3]
    for a in arms:
        v90 = rows["v1 tight @90%"][a].split(" ")[0]; v99 = rows["v1 tight @99%"][a].split(" ")[0]
        p90 = re.search(r"\(([^)]*)\)", rows["v1 tight @90%"][a]); p99 = re.search(r"\(([^)]*)\)", rows["v1 tight @99%"][a])
        try: gt = f"{float(v90) * OL[wl]:.0f}"
        except ValueError: gt = "—"
        print(f"| ({wl}) | {a} | {v90} | {gt} | {p90.group(1) if p90 else '基準'} | {v99} | {p99.group(1) if p99 else '基準'} |")
    winners[wl] = {k: (v[[h for h in head if h.startswith('winner')][0]], v["判定"]) for k, v in rows.items()}
print("\n各家族勝者（FINAL）：\n")
fams = ["v1 tight @90%", "v1 tight @99%", "Sarathi P99 TBT<=3T_iter", "Sarathi P99 TBT<=5T_iter", "Sarathi P99 TBT<=10T_iter",
        "deadline TBT_slo=2T_iter @90%", "deadline TBT_slo=3T_iter @90%", "deadline TBT_slo=5T_iter @90%", "joint @90%", "joint @99%"]
print("| SLO | " + " | ".join(f"({w})" for w in winners) + " |"); print("|--|" + "--|" * len(winners))
for f in fams:
    cells = []
    for w in winners:
        t, stt = winners[w].get(f, ("—", ""))
        t = re.sub(r"\*\*", "", t).replace("undetermined (bounds overlap / grid too high)", "判不出")
        cells.append(t)
    print(f"| {f} | " + " | ".join(cells) + " |")
print("\nPD 臂切 chunk 的比例（adapt.csv：每個形成的 prefill batch 記一筆）：\n")
for wl in "abcd":
    key = _key(wl)
    if key not in SCEN: continue
    for lab, (stem, dirs, j) in SCEN[key]["arms"].items():
        if "pd_prio" not in lab: continue
        f = glob.glob(f"{R}{dirs[0]}/{stem}.adapt.csv")
        if not f: print(f"- ({wl}) {lab}: adapt.csv missing"); continue
        rs = [r for r in csv.DictReader(open(f[0])) if r.get("decision") in ("chunk", "whole")]
        n = len(rs); c = sum(r["decision"] == "chunk" for r in rs)
        lg = glob.glob(f"{R}{dirs[0]}/{stem}.server.log"); extra = ""
        if lg:
            last = [l for l in open(lg[0], errors="ignore") if "[vp_pdmux] prefill launches" in l]
            if last:
                m = re.search(r"prefill launches (\d+).*chunk batches (\d+).*pipelined mid chunks (\d+).*req-pool reuse hits (\d+)", last[-1])
                if m: extra = f"; server log: {m.group(2)} of {m.group(1)} prefill launches contained a chunk, {m.group(3)} pipelined middle chunks, reuse while the step was running = {m.group(4)}"
        print(f"- ({wl}) {lab} (job {j}): chunk-mode decisions {c}/{n} ({c / max(1, n):.1%}){extra}")
