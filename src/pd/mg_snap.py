"""P2 single-agreement smoke extra checks (pd/MULTIGPU_P2_DESIGN.md section 18), on top of mg_gate2.py.
usage: python3 mg_snap.py <dir> <mixed> <pdgo>
S1: pdgo agreement calls per iteration == 1.000 in every agree.jsonl window of both ranks (snapshot is the only agreement).
S2: solo (bs 1, 64 requests) texts of pdgo == mixed, 64/64.
Report: agreement us per decode step and share of the decode step interval in loaded windows (<= 2 iterations per decode step).
"""
import json
import os
import sys

D, M, P = sys.argv[1:4]
FAIL = []


def ck(c, msg):
    print(("PASS " if c else "FAIL ") + msg)
    if not c:
        FAIL.append(msg)


for r in "01":
    f = os.path.join(D, f"{P}.r{r}.agree.jsonl")
    R = [json.loads(l) for l in open(f) if l.strip()] if os.path.exists(f) else []
    R = [x for x in R if x.get("iters")]
    cpi = [round(x["calls_per_iter"], 6) for x in R]
    ck(bool(R) and all(c == 1.0 for c in cpi), f"S1 [r{r}] calls per iteration in all {len(R)} windows: {sorted(set(cpi))}")
    L = [x for x in R if x.get("dec_steps", 0) > 1 and x["iters"] <= 2 * x["dec_steps"]]
    if L:
        ta = sum(x["agree_us_total"] for x in L); td = sum(x["dec_steps"] * x["dec_step_us_mean"] for x in L)
        nd = sum(x["dec_steps"] for x in L)
        print(f"   report [r{r}]: loaded windows {len(L)}/{len(R)}: {ta / nd:.1f} us per decode step = {ta / td:.2%} of the decode step interval; "
              f"agree p50 {sorted(x['agree_us_p50'] for x in L)[len(L) // 2]:.1f} us")


def T(a):
    f = os.path.join(D, f"{a}.solo.json")
    return json.load(open(f)).get("generated_texts") if os.path.exists(f) else None


a, b = T(M), T(P)
ok = bool(a) and bool(b) and len(a) == len(b) == 64 and all(x == y for x, y in zip(a, b))
ck(ok, f"S2 solo bs1 pdgo == mixed: {sum(1 for x, y in zip(a or [], b or []) if x == y)}/{len(a or [])}")
print("\nSNAP", "FAIL" if FAIL else "PASS", len(FAIL), "failed")
sys.exit(1 if FAIL else 0)
