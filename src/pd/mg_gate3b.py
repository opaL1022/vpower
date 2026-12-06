"""Multi-GPU P2 gate 3, re-registered after seeing data (pd/MULTIGPU_P2_DESIGN.md section 16).

usage: python3 mg_gate3b.py <dir> <mixed TP2> <pdgo TP2> <mixed TP1> <pdgo TP1>
C1 (computation, primary): solo phase (64 requests sent one at a time, bs 1, greedy): TP2 pdgo texts == TP2 mixed texts for 100%.
C2 (batch-composition reference): (a) r4 x 300 texts: f2 = f(pdgo TP2, mixed TP2), f1 = f(pdgo TP1, mixed TP1);
    pass if f2 >= f1 - 1.96 * sqrt(f1(1-f1)/n + f2(1-f2)/n).
C3 (quality): GSM8K 200 (gsm8k_eval.py): |acc(pdgo TP2) - acc(mixed TP2)| <= 1.96 * sqrt(2 p(1-p)/n), p = pooled accuracy;
    degenerate r4 outputs (zlib ratio < 0.15): |deg(pdgo TP2) - deg(mixed TP2)|/n within the same two-proportion bound.
Validity: every arm has all phase jsons with completed == sent, server logs without RANK MISMATCH / CROSS: / Traceback / HANG:.
Exit 0 = pass. TP1 pairs are reported.
"""
import json
import math
import os
import re
import sys
import zlib

D, M2, P2, M1, P1 = sys.argv[1:6]
FAIL = []


def ck(c, msg):
    print(("PASS " if c else "FAIL ") + msg)
    if not c:
        FAIL.append(msg)


def J(arm, ph):
    f = os.path.join(D, f"{arm}.{ph}.json")
    return json.load(open(f)) if os.path.exists(f) else None


for arm in (M2, P2, M1, P1):
    for ph, nn in (("solo", 64), ("r4", 300)):
        d = J(arm, ph)
        ck(d is not None and d.get("completed") == nn, f"valid [{arm}] {ph} completed {d.get('completed') if d else None} / {nn}")
    g = J(arm, "gsm8k")
    ck(g is not None and g["n"] == 200 and g["errors"] == 0, f"valid [{arm}] gsm8k n {g['n'] if g else None} errors {g['errors'] if g else None}")
    lf = os.path.join(D, arm + ".server.log")
    lg = open(lf, errors="replace").read() if os.path.exists(lf) else ""
    for pat in ("RANK MISMATCH", "CROSS:", "Traceback", "HANG:"):
        ck(lg != "" and pat not in lg, f"valid [{arm}] no '{pat}' in server log")


def T(arm, ph):
    d = J(arm, ph)
    return d.get("generated_texts") if d else None


def f(a, b, ph):
    x, y = T(a, ph), T(b, ph)
    if not x or not y:
        return None, 0
    n = min(len(x), len(y))
    return sum(1 for i in range(n) if x[i] == y[i]) / n, n


# C1
s, n = f(P2, M2, "solo")
ck(s == 1.0 and n == 64, f"C1 solo bs1: TP2 pdgo == TP2 mixed {s} (n {n})")
s1, n1 = f(P1, M1, "solo")
print(f"   report: solo TP1 pdgo == TP1 mixed {s1} (n {n1}); TP2 mixed == TP1 mixed {f(M2, M1, 'solo')[0]}")
# C2
f2, n = f(P2, M2, "r4")
f1, _ = f(P1, M1, "r4")
if f2 is not None and f1 is not None:
    se = math.sqrt(f1 * (1 - f1) / n + f2 * (1 - f2) / n)
    ck(f2 >= f1 - 1.96 * se, f"C2 r4: f(pdgo,mixed) TP2 {f2:.3f} >= TP1 {f1:.3f} - 1.96*{se:.3f} = {f1 - 1.96 * se:.3f}")
else:
    ck(False, "C2 r4 texts present")
print(f"   report: f(mixed TP2, mixed TP1) r4 {f(M2, M1, 'r4')[0]}; f(pdgo TP2, pdgo TP1) r4 {f(P2, P1, 'r4')[0]}")
# C3
g2, gm = J(P2, "gsm8k"), J(M2, "gsm8k")
if g2 and gm:
    n = g2["n"]; a, b = g2["accuracy"], gm["accuracy"]; p = (a + b) / 2
    bd = 1.96 * math.sqrt(2 * p * (1 - p) / n)
    ck(abs(a - b) <= bd, f"C3 gsm8k: acc pdgo TP2 {a:.3f} vs mixed TP2 {b:.3f}, |diff| {abs(a - b):.3f} <= {bd:.3f}")
    disc = sum(1 for x, y in zip(g2["correct"], gm["correct"]) if x != y)
    print(f"   report: discordant questions {disc}; TP1 mixed {J(M1, 'gsm8k')['accuracy'] if J(M1, 'gsm8k') else None}, "
          f"TP1 pdgo {J(P1, 'gsm8k')['accuracy'] if J(P1, 'gsm8k') else None}")
else:
    ck(False, "C3 gsm8k results present")


def deg(arm):
    x = T(arm, "r4") or []
    return sum(1 for t in x if t and len(zlib.compress(t.encode())) / max(1, len(t.encode())) < 0.15), len(x)


dp, n = deg(P2); dm, _ = deg(M2)
if n:
    a, b = dp / n, dm / n; p = (a + b) / 2
    bd = 1.96 * math.sqrt(2 * p * (1 - p) / n)
    ck(abs(a - b) <= bd, f"C3 degenerate r4: pdgo {dp} vs mixed {dm} of {n}, |diff| {abs(a - b):.3f} <= {bd:.3f}")
print(f"   report: degenerate TP1 mixed {deg(M1)[0]}, TP1 pdgo {deg(P1)[0]}")
print("\nGATE3b", "FAIL" if FAIL else "PASS", len(FAIL), "failed")
sys.exit(1 if FAIL else 0)
