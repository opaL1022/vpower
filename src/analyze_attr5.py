#!/usr/bin/env python3
"""Converged ledger: each arm's last J/launch x its launches over the trace (t > 8), vs truth. Usage: analyze_attr5.py <dir>"""
import csv, os, sys
D = sys.argv[1]
def load(n): return [{k: float(v) for k, v in x.items() if v != ""} for x in csv.DictReader(open(os.path.join(D, n + ".csv")))]
def lr(rows):
    a, b = rows[0], rows[-1]; dt = b["t"] - a["t"]
    return dict(W=(b["mJ"] - a["mJ"]) / 1e3 / dt, l={k[7:]: (b[k] - a[k]) / dt for k in a if k.startswith("launch_")})
P0 = lr(load("idleA"))["W"]; J = {}
for s in "soloG750 solo_H solo_L soloA4 soloA6".split():
    v = []
    for d in "12":
        if os.path.exists(os.path.join(D, f"{s}_{d}.csv")):
            q = lr(load(f"{s}_{d}")[8:]); n = next(iter(q["l"])); v.append((q["W"] - P0) / q["l"][n])
    J[s] = sum(v) / len(v)
CO = {"A4L": dict(A="soloA4", G="solo_L"), "A4H": dict(A="soloA4", H="solo_H"), "A6G": dict(A="soloA6", G="soloG750"), "GH": dict(G="soloG750", H="solo_H"), "A6GH": dict(A="soloA6", G="soloG750", H="solo_H")}
E = []
for arm, sol in CO.items():
    for rd in "123":
        q = lr([x for x in load(f"{arm}_{rd}") if x["t"] > 8]); ns = list(q["l"])
        c = list(csv.DictReader(open(os.path.join(D, f"{arm}_{rd}.ctl.csv"))))[-1]
        name = {n: next(k for k in c if k.startswith("j_" + n)) for n in ns}
        tr = {n: q["l"][n] * J[sol[n]] for n in ns}; le = {n: q["l"][n] * float(c[name[n]]) for n in ns}
        T, L = sum(tr.values()), sum(le.values())
        print(f"{arm}_{rd}", " ".join(f"{n} {100*tr[n]/T:.1f}/{100*le[n]/L:.1f}" for n in ns), f"| sum J pred {L:.0f} vs dyn {q['W']-P0:.0f} W")
        E += [abs(100 * tr[n] / T - 100 * le[n] / L) for n in ns]
print(f"mean abs err {sum(E)/len(E):.1f} pp, max {max(E):.1f} pp, n={len(E)}")
