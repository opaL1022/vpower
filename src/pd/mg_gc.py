"""P2 green-ctx TP2 smoke extra conditions (pd/MULTIGPU_P2_DESIGN.md section 20), on top of mg_gate2.py and mg_snap.py.
usage: python3 mg_gc.py <result dir> <green-ctx arm>
G1 partition in effect on both ranks: "layout=spread40 ... decode 40 SMs" twice, "decode stream runs on 40 SMs" with SM ids disjoint
   from the prefill stream's, and sm_counts listing (92, 40).
G2 stream-group choices identical across ranks (sidx.csv, per thread, same (sidx, bs, split) sequence) and the split group used.
G3 no hang: every bench phase rc=0, no "HANG" line, server not killed by the watchdog (exit 7).
Report only: agreement wait decomposition (peer_late / post) per rank, loaded windows.
"""
import csv
import glob
import json
import os
import re
import sys

D, ARM = sys.argv[1], sys.argv[2]
F = []


def ck(c, m):
    print(("PASS " if c else "FAIL ") + m)
    if not c:
        F.append(m)


lg = open(os.path.join(D, f"{ARM}.server.log"), errors="replace").read().replace("\r", "\n")
lay = re.findall(r"layout=spread40 requested \S+ -> prefill (\d+) SMs groups .*?decode (\d+) SMs", lg)
ck(len(lay) >= 2 and all(d == "40" for _, d in lay), f"G1 spread40 green ctx created on both ranks (lines {lay})")
sm = {}
for nm, n, ids in re.findall(r"\[vp_pdmux\] (prefill|decode) stream runs on (\d+) SMs: \[([^\]]*)\]", lg):
    sm.setdefault(nm, []).append(set(int(x) for x in ids.split(",") if x.strip()))
ok = len(sm.get("decode", [])) >= 2 and all(len(s) == 40 for s in sm["decode"]) and \
    all(not (a & b) for a, b in zip(sm["decode"], sm.get("prefill", [])))
ck(ok, f"G1 decode stream measured on 40 SMs disjoint from prefill ({[len(s) for s in sm.get('decode', [])]} decode, "
       f"{[len(s) for s in sm.get('prefill', [])]} prefill)")
ck("(92, 40)" in "".join(re.findall(r"sm_counts \(prefill_sm, decode_sm\): (.*)", lg)), "G1 sm_counts includes (92, 40)")


def rows(r):
    p = os.path.join(D, f"{ARM}.r{r}.sidx.csv")
    return list(csv.DictReader(open(p))) if os.path.exists(p) else None


a, b = rows(0), rows(1)
if a is None or b is None:
    ck(False, "G2 sidx.csv of both ranks present")
else:
    for th in sorted(set(x["thread"] for x in a) | set(x["thread"] for x in b)):
        sa = [(x["sidx"], x["bs"], x["split"]) for x in a if x["thread"] == th]
        sb = [(x["sidx"], x["bs"], x["split"]) for x in b if x["thread"] == th]
        m = min(len(sa), len(sb))
        ck(m > 0 and sa[:m] == sb[:m] and abs(len(sa) - len(sb)) <= 2, f"G2 [{th}] stream-group sequence identical ({len(sa)} / {len(sb)})")
    hist = {}
    for x in a:
        hist[x["sidx"]] = hist.get(x["sidx"], 0) + 1
    ck(hist.get("1", 0) > 0, f"G2 split group (sidx 1) used; rank0 sidx histogram {dict(sorted(hist.items()))}")

out = open(os.path.join(D, "job.out"), errors="replace").read()
ph = re.findall(rf"{re.escape(ARM)}\.(\S+) rc=(\d+)", out)
ck(len(ph) >= 3 and all(rc == "0" for _, rc in ph), f"G3 all bench phases rc=0 ({ph})")
ck("HANG" not in lg, "G3 no watchdog HANG line")

print("\n== report only: agreement wait decomposition")
for r in (0, 1):
    p = glob.glob(os.path.join(D, f"{ARM}.r{r}.agree.jsonl"))
    if not p:
        continue
    W = [json.loads(l) for l in open(p[0])]
    L = [w for w in W if w.get("dec_steps", 0) > 0 and w["iters"] / w["dec_steps"] <= 2 and "wd_n" in w]
    for nm, S in (("all", [w for w in W if "wd_n" in w]), ("loaded", L)):
        n = sum(w["wd_n"] for w in S)
        if not n:
            continue
        pl = sum(w["peer_late_us_total"] for w in S) / n; po = sum(w["post_us_total"] for w in S) / n
        la = sum(w["last_arrival_share"] * w["wd_n"] for w in S) / n
        print(f"r{r} {nm} ({len(S)} windows, {n} agreements): mean peer_late {pl:.0f} us + post {po:.0f} us; this rank last {la:.2f}")
print(f"\nGC {'PASS' if not F else 'FAIL'} {len(F)} failed")
sys.exit(1 if F else 0)
