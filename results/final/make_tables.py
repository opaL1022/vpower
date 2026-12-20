"""make_tables.py -- rescore results/final/raw under every SLO family and write goodput.csv, attainment.csv, trace_check.txt, tables.md.
Scorer: src/pd/score_multi.py (TBT=step), reference = results/final/ref/<workload>.solo.json. usage: python3 results/final/make_tables.py"""
import csv, glob, hashlib, json, os, re, subprocess, sys
from concurrent.futures import ThreadPoolExecutor

D = os.path.dirname(os.path.abspath(__file__)); SC = os.path.join(D, "../../src/pd/score_multi.py")
ARMS = [("L4S", "**L4S（最終版）**"), ("L4", "L4：L4S 不開 EAGLE3"), ("B0", "B0：SGLang mixed，chunk 4096"), ("mixed2048", "mixed，chunk 2048"),
        ("mixed1024", "mixed，chunk 1024"), ("B0S", "B0S：B0＋EAGLE3"), ("MuxWise", "MuxWise 公開版"), ("semi-PD", "semi-PD 型"),
        ("fixed-SM", "固定切 SM（decode 40／prefill 92）")]
WL = "abcd"


def run(job):
    w, k = job
    env = dict(os.environ, TBT="step", V1_K=k, SARATHI_MS="2 3 5 10", ATT="1")
    arms = [f"{a}={D}/raw/{w}/{a}/*.r*.json" for a, _ in ARMS]
    return job, subprocess.run([sys.executable, SC, f"{D}/ref/{w}.solo.json"] + arms, env=env, capture_output=True, text=True, check=True).stdout


G, ATT, REF = {}, [], {}
with ThreadPoolExecutor(4) as ex:
    for (w, k), out in ex.map(run, [(w, k) for k in ("7.5", "10") for w in WL]):
        fam = None
        for l in out.splitlines():
            if l.startswith("ref:"):
                REF[w] = l
            if l.startswith("#### "):
                fam = l[5:].split(" (")[0].strip()
                fam = fam.replace("v1 tight", "v1 k=" + k)
            elif fam and l.startswith("| ") and not l.startswith("| arm"):
                c = [x.strip() for x in l.strip("|").split("|")]
                if fam.startswith("attainment"):
                    if k == "7.5":
                        for p in c[1].split("; "):
                            r, v = p.split(": "); ATT.append([w, c[0], r[1:]] + v.split(" / "))
                elif k == "7.5" or fam.startswith("v1"):
                    G[(fam, w, c[0])] = (c[1], c[2])
FAM = [("v1 k=7.5", "v1，k=7.5（主指標）"), ("v1 k=10", "v1，k=10（較寬鬆）"), ("deadline k=2", "逐 token 期限，k=2"), ("deadline k=3", "逐 token 期限，k=3"),
       ("deadline k=5", "逐 token 期限，k=5"), ("joint", "joint：TTFT 達標且 P99 TBT ≤ 5 倍"), ("sarathi m=2", "TBT 容量，m=2"), ("sarathi m=3", "TBT 容量，m=3"),
       ("sarathi m=5", "TBT 容量，m=5"), ("sarathi m=10", "TBT 容量，m=10")]
with open(f"{D}/goodput.csv", "w", newline="") as f:
    o = csv.writer(f); o.writerow(["slo", "level", "workload", "system", "goodput_req_s"])
    for k, _ in FAM:
        for i, lv in enumerate(("p90_tbt", "p99_tbt") if k.startswith("sarathi") else ("90pct_requests", "99pct_requests")):
            for w in WL:
                for a, _ in ARMS:
                    o.writerow([k, lv, w, a, G[(k, w, a)][i]])
with open(f"{D}/attainment.csv", "w", newline="") as f:
    o = csv.writer(f); o.writerow(["workload", "system", "rate_req_s", "v1_k7.5", "deadline_k3", "joint"]); o.writerows(ATT)
with open(f"{D}/tables.md", "w") as f:
    for k, n in FAM:
        for i, lv in enumerate(("P90 TBT", "P99 TBT") if k.startswith("sarathi") else ("90% 請求達標", "99% 請求達標")):
            f.write(f"\n#### {n}，{lv}\n\n| 系統 | (a) | (b) | (c) | (d) |\n|--|--:|--:|--:|--:|\n")
            for a, t in ARMS:
                v = [G[(k, w, a)][i] for w in WL]
                f.write(f"| {t} | " + " | ".join(f"**{x}**" if a == "L4S" else x for x in v) + " |\n")
bad = 0
with open(f"{D}/trace_check.txt", "w") as f:   # same requests for every system at each shared rate
    for w in WL:
        f.write(f"({w}) {REF[w]}\n"); H = {}
        for a, _ in ARMS:
            for p in glob.glob(f"{D}/raw/{w}/{a}/*.r*.json"):
                r = re.search(r"\.r([0-9.]+)\.json$", p).group(1); j = json.load(open(p))
                H.setdefault(float(r), {})[a] = hashlib.sha256(json.dumps([float(r), len(j["input_lens"]), j["input_lens"], j["output_lens"]]).encode()).hexdigest()[:16]
        for r in sorted(H):
            ok = len(set(H[r].values())) == 1; bad |= not ok
            miss = [a for a, _ in ARMS if a not in H[r]]
            f.write(f"  r{r:g}: {'OK' if ok else 'MISMATCH ' + json.dumps(H[r])} systems={len(H[r])}" + (f" not tested: {', '.join(miss)}" if miss else "") + "\n")
sys.exit(2 if bad else 0)
