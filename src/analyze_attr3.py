#!/usr/bin/env python3
"""S32 replay, third pass. Solo table: J/launch and its spread; additivity of launch- vs busy-based prediction on co-runs;
J/launch recovered from dither phases only (G vf square wave, 4 s) by phase-averaged regression, first 1 s of a phase dropped."""
import csv, os, sys
D, P0 = sys.argv[1], float(sys.argv[2])
def load(n):
    p = os.path.join(D, n + ".csv")
    return [{k: float(v) for k, v in x.items()} for x in csv.DictReader(open(p))] if os.path.exists(p) else None
def rates(rows):
    a, b = rows[0], rows[-1]; dt = b["t"] - a["t"]
    ns = [k[7:] for k in a if k.startswith("launch_")]
    return dict(dt=dt, W=(b["mJ"] - a["mJ"]) / 1e3 / dt, mhz=sum(x["mhz"] for x in rows) / len(rows),
                cap=sum(int(x["reasons"]) & 0x84 != 0 for x in rows) / len(rows),
                l={n: (b[f"launch_{n}"] - a[f"launch_{n}"]) / dt for n in ns},
                x={n: sum(b[f"b{c}_{n}"] - a[f"b{c}_{n}"] for c in range(3)) / 1e6 / dt for n in ns})
J, B = {}, {}
for stem in "solo_G solo_H solo_L soloG750 soloA4 soloA6 soloA8".split():
    v = []
    for rd in "12":
        r = load(f"{stem}_{rd}")
        if r:
            q = rates(r[8:]); n = next(iter(q["l"])); v.append(((q["W"] - P0) / q["l"][n], (q["W"] - P0) / q["x"][n]))
    J[stem] = sum(x[0] for x in v) / len(v); B[stem] = sum(x[1] for x in v) / len(v)
    print(f"{stem:9s} " + " ".join(f"{x[0]*1e3:7.1f} mJ/launch {x[1]:4.0f} W/busy" for x in v))
CO = {"GH": dict(G="solo_G", H="solo_H"), "GL": dict(G="solo_G", H="solo_L"), "A4L": dict(A="soloA4", G="solo_L"), "A4H": dict(A="soloA4", H="solo_H"),
      "A6G": dict(A="soloA6", G="solo_G"), "A6G_b": dict(A="soloA6", G="soloG750"), "A6G_d": dict(A="soloA6", G="soloG750"), "GH_d": dict(G="soloG750", H="solo_H")}
print("\nadditivity: measured dyn W vs predicted; first tenant share")
print("arm        mhz cap%  meas | launch  err% share | busy   err% share")
for arm, sol in CO.items():
    for rd in "12":
        r = load(f"{arm}_{rd}")
        if not r: continue
        q = rates(r[8:]); ns = list(q["l"]); y = q["W"] - P0
        L = {n: q["l"][n] * J[sol[n]] for n in ns}; K = {n: q["x"][n] * B[sol[n]] for n in ns}
        print(f"{arm+'_'+rd:10s} {q['mhz']:4.0f} {100*q['cap']:3.0f} {y:5.0f} | {sum(L.values()):5.0f} {100*(sum(L.values())/y-1):+5.0f} {100*L[ns[0]]/sum(L.values()):5.1f} | {sum(K.values()):5.0f} {100*(sum(K.values())/y-1):+5.0f} {100*K[ns[0]]/sum(K.values()):5.1f}")
print("\ndither phases (low = G at vf 400): W, MHz, cap%, launches/s")
for arm in ("A6G_d_1", "GH_d_1"):
    r = load(arm); P = {0: [], 1: []}
    for k in range(8):
        rows = [x for x in r if k * 4 + 1 <= x["t"] < (k + 1) * 4]
        if len(rows) > 4:
            q = rates(rows); P[k % 2].append(q)
            print(arm, "low " if k % 2 == 0 else "free", f"{q['W']:4.0f} W {q['mhz']:4.0f} MHz cap {100*q['cap']:3.0f}%", {n: round(v) for n, v in q["l"].items()}, "vf", int(rows[-1]["vf_G"]))
    ns = list(P[0][0]["l"]); a, b = ns
    # 2 unknowns from low phases only (free phases are capped)
    low = P[0]; S = lambda f: sum(f(q) for q in low)
    aa, bb, ab = S(lambda q: q["l"][a] ** 2), S(lambda q: q["l"][b] ** 2), S(lambda q: q["l"][a] * q["l"][b])
    ay, by = S(lambda q: q["l"][a] * (q["W"] - P0)), S(lambda q: q["l"][b] * (q["W"] - P0))
    d = aa * bb - ab * ab
    print("  LS on low phases: J/launch", a, round((ay * bb - by * ab) / d * 1e3, 1), b, round((by * aa - ay * ab) / d * 1e3, 1), "mJ")
