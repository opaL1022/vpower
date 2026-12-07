"""PP evaluation report (pd/MULTIGPU_PP.md section 2) for job mg_pp1 (982460).
usage: python3 mg_pp_report.py <pp result dir> <job> <978755 dir> <974399 dir>
Prints: health (rc / completed / pre-SIGTERM Traceback etc.), score_multi v1 + deadline k=3 + per-rate attainment for
PP2 / TP2 / TP2 noov (SLO ref = 978755 TP2 mixed solo, as in mg_gate4.py), per-rate stats (tok/s, TPOT p50, P99 ITL,
TTFT p50/p99), v1 miss split (TTFT-only / TPOT-only / both), PP microbatch composition per rate (mixed mb = one
"Prefill batch" line per stage; pure-decode mb ~= "Decode batch" lines x decode_log_interval 40 -- approximate, the
counter only advances on pure-decode batches), GPU util / power p50 per rate (first 20% of each window dropped),
and the single-GPU (TP1) 974399 arms rescored with the same TP2 ref (DP2 ceiling = 2 x TP1 goodput, Poisson split).
"""
import csv
import glob
import json
import os
import re
import statistics as st
import subprocess
import sys

B, J, G4, T1 = sys.argv[1:5]
HERE = os.path.dirname(os.path.abspath(__file__))
WL = {"a": [8, 12, 16, 20, 24, 28, 32], "c": [2, 3, 4, 5, 6, 7, 8]}
NR = {"a": 1000, "c": 600}
PDG = "pdpriogo_p256_v3_kE_kL_kI_kV4096_kO_kX4_kC"
ARMS = lambda w: [("PP2", f"mgppP{w}1_{J}", "mixed4096_p256", f"mgppP_{J}_{w}.out"),
                  ("TP2", f"mgppT{w}1_{J}", "mixed4096_p256", f"mgppT_{J}_{w}.out"),
                  ("TP2noov", f"mgppT{w}1_{J}", "mixed4096_noov_p256", f"mgppT_{J}_{w}.out")]


def pct(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(q * len(v)))] if v else float("nan")


def windows(out, arm):
    W, prev = {}, None
    for l in open(out, errors="replace"):
        m = re.search(re.escape(arm) + r"\.(\w+) rc=(\d+) (\d\d:\d\d:\d\d)", l)
        if m:
            W[m.group(1)] = (prev, m.group(3), int(m.group(2)))
            prev = m.group(3)
    return W


def prelog(d, arm):
    p = os.path.join(B, d, f"{arm}.server.log")
    s = open(p, errors="replace").read() if os.path.exists(p) else ""
    return s[:s.find("SIGTERM received")] if "SIGTERM received" in s else s


def score(ref, specs, extra_env=None):
    env = dict(os.environ, **(extra_env or {}))
    p = subprocess.run([sys.executable, os.path.join(HERE, "score_multi.py"), ref] + specs, capture_output=True, text=True, env=env)
    keep, out = False, []
    for l in p.stdout.splitlines():
        if l.startswith("ref:"):
            out.append(l)
        if re.match(r"^#+ ", l):
            keep = bool(re.search(r"v1 tight|deadline k=3|attainment per rate", l))
        if keep:
            out.append(l)
    return "\n".join(out)


for w, rates in WL.items():
    ref = os.path.join(G4, f"mgg4{w}1_978755_A", "mixed4096_p256.solo.json")
    print(f"\n######## workload ({w})")
    # health
    for lab, d, arm, out in ARMS(w):
        W = windows(os.path.join(B, out), arm)
        lg = prelog(d, arm)
        comp = []
        for k in ["warm", "solo"] + [f"r{r}" for r in rates]:
            f = os.path.join(B, d, f"{arm}.{k}.json")
            c = json.load(open(f)).get("completed") if os.path.exists(f) else None
            comp.append(c == (64 if k in ("warm", "solo") else NR[w]))
        bad = {p: lg.count(p) for p in ("Traceback", "FATAL", "HANG", "RANK MISMATCH", "out of memory")}
        print(f"health [{lab}] rc all 0: {all(v[2] == 0 for v in W.values())} ({len(W)} phases); completed all: {all(comp)}; "
              f"healthy=1: {'healthy=1' in open(os.path.join(B, out), errors='replace').read()}; pre-SIGTERM counts {bad}")
    specs = [f"{lab}={os.path.join(B, d, arm)}.r[0-9]*.json" for lab, d, arm, _ in ARMS(w)]
    print(score(ref, specs + [f"TP2_978755={os.path.join(G4, f'mgg4{w}1_978755_A', 'mixed4096_p256')}.r[0-9]*.json"], {"ATT": "1"}))
    # stats + miss split
    rj = json.load(open(ref))
    tp = st.median([sum(l) / len(l) for l in rj["itls"] if l]) * 1e3
    tt = st.median([t for t in rj["ttfts"] if t]) * 1e3
    print(f"\nper-rate stats; v1 SLO: TPOT <= {7.5 * tp:.1f} ms, TTFT <= {7.5 * tt:.0f} ms (median solo TTFT; scorer interpolates by length)")
    print("| arm | rate | out tok/s | TPOT p50 | P99 ITL | TTFT p50 | TTFT p99 | v1 miss TTFT/TPOT/both |\n|--|--:|--:|--:|--:|--:|--:|--|")
    for lab, d, arm, _ in ARMS(w):
        for k in ["solo"] + [f"r{r}" for r in rates]:
            x = json.load(open(os.path.join(B, d, f"{arm}.{k}.json")))
            itl = [i * 1e3 for l in x["itls"] for i in l]
            tpo = [sum(l) / len(l) * 1e3 for l in x["itls"] if l]
            ttf = [t * 1e3 for t in x["ttfts"] if t]
            a = b = c = 0
            for t, l in zip(x["ttfts"], x["itls"]):
                if not l:
                    continue
                m1, m2 = t * 1e3 > 7.5 * tt, sum(l) / len(l) * 1e3 > 7.5 * tp
                a += m1 and not m2; b += m2 and not m1; c += m1 and m2
            print(f"| {lab} | {k} | {x['output_throughput']:.0f} | {st.median(tpo):.2f} | {pct(itl, .99):.1f} | {st.median(ttf):.0f} | {pct(ttf, .99):.0f} | {a}/{b}/{c} |")
    # PP microbatch composition (stage PP0; PP1 identical) and TP2 for contrast
    print("\nbatch composition per rate (mixed = 'Prefill batch' lines; pure decode ~= 'Decode batch' lines x 40)")
    for lab, d, arm, out in ARMS(w)[:2]:
        lg = prelog(d, arm)
        rk = "PP0" if lab == "PP2" else "TP0"
        L = [(l[12:20], l) for l in lg.splitlines() if f" {rk}]" in l and ("Prefill batch" in l or "Decode batch" in l)]
        W = windows(os.path.join(B, out), arm)
        for k in [f"r{r}" for r in rates]:
            a0, b0, _ = W[k]
            P = [l for t, l in L if a0 < t <= b0 and "Prefill" in l]
            D = [l for t, l in L if a0 < t <= b0 and "Decode" in l]
            rp = [int(re.search(r"#running-req: (\d+)", l).group(1)) for l in P]
            q = [int(re.search(r"#queue-req: (\d+)", l).group(1)) for l in P]
            g = sum("cuda graph: True" in l for l in P)
            print(f"  [{lab}] {k}: mixed {len(P)}, pure decode ~{len(D) * 40}, mixed share {len(P) / max(1, len(P) + 40 * len(D)):.2f}; "
                  f"running at mixed p50 {st.median(rp) if rp else 0}; queue p50 {st.median(q) if q else 0}; prefill graph {g}/{len(P)}")
    # GPU util / power
    print("\nGPU util (nvidia-smi, not a busy fraction under NCCL spin) / power p50 per rate")
    for lab, d, arm, out in ARMS(w):
        W = windows(os.path.join(B, out), arm)
        rows = list(csv.reader(open(os.path.join(B, d, "gpu.csv"))))[1:]
        s = []
        for k in [f"r{r}" for r in rates]:
            a0, b0, _ = W[k]
            v = []
            for gi in "01":
                R = [x for x in rows if a0 < x[0].split()[1][:8] <= b0 and x[1].strip() == gi]
                R = R[len(R) // 5:]
                v.append(f"{st.median([float(x[2].split()[0]) for x in R]):.0f}%/{st.median([float(x[4].split()[0]) for x in R]):.0f}W")
            s.append(f"{k} {' '.join(v)}")
        print(f"  [{lab}] " + "; ".join(s))
    # TP1 rescored with the TP2 ref -> DP2 ceiling
    o = 0 if w == "a" else 4
    t1 = [f"TP1mixed={T1}/g{o}/mixed4096_p256_v3.r[0-9]*.json", f"TP1pdgo={T1}/g{o + 1}/{PDG}.r[0-9]*.json",
          f"TP1M2b={T1}/g{o + 2}/{PDG}_kcM2b.r[0-9]*.json"]
    print(f"\nsingle-GPU 974399 arms rescored with the same TP2 ref (DP2 ceiling = 2 x these):")
    print(score(ref, t1))
