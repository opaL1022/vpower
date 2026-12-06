"""Multi-GPU P2 gate 3 (numerics; pd/MULTIGPU_P2_DESIGN.md section 5). Same prompts, greedy, per-request generated texts.
usage: python3 mg_gate3.py <result dir> <phase> <mixed> <mixed_r2> <pdgo> [<tp1 mixed>]
Pass: f(pdgo, mixed) and f(pdgo, mixed_r2) >= f(mixed, mixed_r2) - 1.96*sqrt(f(1-f)/n)  (f = share of identical texts), and
      degenerate pdgo outputs (zlib ratio < 0.15) <= max over the two mixed arms. TP2 vs TP1 is reported only.
"""
import json
import math
import os
import sys
import zlib

D, PH = sys.argv[1], sys.argv[2]
arms = sys.argv[3:]


def texts(arm):
    d = json.load(open(os.path.join(D, f"{arm}.{PH}.json")))
    return d["generated_texts"]


T = {a: texts(a) for a in arms}
n = min(len(v) for v in T.values())


def f(a, b):
    return sum(1 for i in range(n) if T[a][i] == T[b][i]) / n


def firstdiv(a, b):
    out = []
    for i in range(n):
        x, y = T[a][i], T[b][i]
        if x != y:
            k = next((j for j in range(min(len(x), len(y))) if x[j] != y[j]), min(len(x), len(y)))
            out.append(k)
    out.sort()
    return (len(out), out[len(out) // 2] if out else None)


def degen(a):
    return sum(1 for t in T[a][:n] if t and len(zlib.compress(t.encode())) / max(1, len(t.encode())) < 0.15)


mix, mix2, pdg = arms[0], arms[1], arms[2]
fmm = f(mix, mix2)
lo = fmm - 1.96 * math.sqrt(max(fmm * (1 - fmm), 1e-12) / n)
fpm, fpm2 = f(pdg, mix), f(pdg, mix2)
print(f"n {n}; noise f(mixed, mixed_r2) {fmm:.3f} -> lower bound {lo:.3f}")
print(f"f(pdgo, mixed) {fpm:.3f}; f(pdgo, mixed_r2) {fpm2:.3f}")
for a, b in ((mix, mix2), (pdg, mix), (pdg, mix2)):
    print(f"  first divergence (chars) {a} vs {b}: n_div, median position = {firstdiv(a, b)}")
dg = {a: degen(a) for a in arms}
print("degenerate outputs (zlib ratio < 0.15):", dg)
ok = fpm >= lo and fpm2 >= lo and dg[pdg] <= max(dg[mix], dg[mix2])
if len(arms) > 3:
    t1 = arms[3]
    print(f"report only: f(mixed TP2, mixed TP1) {f(mix, t1):.3f}; f(pdgo TP2, mixed TP1) {f(pdg, t1):.3f}; first div {firstdiv(mix, t1)}")
print("GATE3", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
