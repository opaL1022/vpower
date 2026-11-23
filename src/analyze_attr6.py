#!/usr/bin/env python3
"""Zero-probe attribution replay: per-tenant J/launch by RLS on launch rates (dyn W = sum J_n x launches/s), over raw traces.
Truth as in analyze_attr: launches x solo J/launch of the same node. Windows: every x 0.25 s. gate: skip windows below 97 %
of fmax. Usage: analyze_attr6.py <dir> [every] [lam]"""
import csv, os, sys
D = sys.argv[1]
EV = int(sys.argv[2]) if len(sys.argv) > 2 else 2
LAM = float(sys.argv[3]) if len(sys.argv) > 3 else 0.995
FMAX = 1980.0


def load(n):
    p = os.path.join(D, n + ".csv")
    return [{k: float(v) for k, v in x.items() if v != ""} for x in csv.DictReader(open(p))] if os.path.exists(p) else None


def tn(r):
    return [k[7:] for k in r[0] if k.startswith("launch_")]


def mean_rate(r):
    a, b = r[0], r[-1]
    dt = b["t"] - a["t"]
    return (b["mJ"] - a["mJ"]) / 1e3 / dt, {n: (b[f"launch_{n}"] - a[f"launch_{n}"]) / dt for n in tn(r)}


def rls(r, P0, gate, J0):
    ns = tn(r)
    th = [J0.get(n, 0.5) for n in ns]
    d = len(ns)
    Pm = [[10.0 if i == j else 0.0 for j in range(d)] for i in range(d)]
    used = 0
    for i in range(8, len(r) - EV, EV):
        a, b = r[i], r[i + EV]
        dt = b["t"] - a["t"]
        if gate and sum(r[k]["mhz"] for k in range(i, i + EV + 1)) / (EV + 1) < 0.97 * FMAX:
            continue
        x = [max(0.0, (b[f"launch_{n}"] - a[f"launch_{n}"]) / dt) / 100.0 for n in ns]  # per 100 launches/s
        if sum(x) < 0.01:
            continue
        y = max((b["mJ"] - a["mJ"]) / 1e3 / dt - P0, 0.0)
        Px = [sum(Pm[p][q] * x[q] for q in range(d)) for p in range(d)]
        den = LAM + sum(x[p] * Px[p] for p in range(d))
        K = [Px[p] / den for p in range(d)]
        e = y - sum((th[p] * 100.0) * x[p] for p in range(d))
        th = [max(0.0, th[p] + K[p] * e / 100.0 * 100.0 / 100.0) for p in range(d)]
        Pm = [[(Pm[p][q] - K[p] * Px[q]) / LAM for q in range(d)] for p in range(d)]
        used += 1
    return dict(zip(ns, th)), used


idle = load("idleA")
P0 = mean_rate(idle)[0]
SOLO = {}
for f in sorted(os.listdir(D)):
    if f.startswith("solo") and f.endswith(".csv"):
        nm = f[:-4]
        r = load(nm)[8:]
        W, l = mean_rate(r)
        n = tn(r)[0]
        if l[n] > 1:
            SOLO.setdefault(nm.rsplit("_", 1)[0], []).append((W - P0) / l[n])
SOLO = {k: sum(v) / len(v) for k, v in SOLO.items()}
print(f"P0 {P0:.0f}", {k: round(v * 1e3) for k, v in SOLO.items()})
G = "soloG750" if "soloG750" in SOLO else "solo_G"
AW = {"A4L": dict(A="soloA4", G="solo_L"), "A4H": dict(A="soloA4", H="solo_H"), "A6G": dict(A="soloA6", G=G),
      "A6G_b": dict(A="soloA6", G=G), "A6G_d": dict(A="soloA6", G=G), "GH": dict(G=G, H="solo_H"), "GH_d": dict(G=G, H="solo_H"),
      "GL": dict(G=G, H="solo_L"), "A6GH": dict(A="soloA6", G=G, H="solo_H")}
err = {"all": [], "gate": []}
print("arm        W   MHz | truth% | all: J mJ/share | gate: J mJ/share used")
for arm, sol in AW.items():
    for rd in "123":
        r = load(f"{arm}_{rd}")
        if not r or not all(v in SOLO for v in sol.values()):
            continue
        W, l = mean_rate(r[8:])
        ns = tn(r)
        tr = {n: l[n] * SOLO[sol[n]] for n in ns}
        tt = sum(tr.values()) or 1
        mh = sum(x["mhz"] for x in r[8:]) / len(r[8:])
        out = []
        for mode in ("all", "gate"):
            th, u = rls(r, P0, mode == "gate", {})
            s = {n: th[n] * l[n] for n in ns}
            ss = sum(s.values()) or 1
            for n in ns:
                err[mode].append(abs(100 * s[n] / ss - 100 * tr[n] / tt))
            out.append(" ".join(f"{n}:{th[n]*1e3:.0f}/{100*s[n]/ss:.0f}%" for n in ns) + (f" u{u}" if mode == "gate" else ""))
        print(f"{arm+'_'+rd:9s} {W:4.0f} {mh:4.0f} | " + " ".join(f"{n}:{100*tr[n]/tt:.0f}" for n in ns) + " | " + out[0] + " | " + out[1])
for k, v in err.items():
    if v:
        print(k, f"mean {sum(v)/len(v):.1f} pp max {max(v):.1f} n={len(v)}")
