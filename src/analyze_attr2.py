#!/usr/bin/env python3
"""S32 replay, second pass: batch non-negative LS of per-feature W/busy-s on uncapped windows only.
Features per tenant-and-class vs per class; window length; intercept fixed. Truth as in analyze_attr.py."""
import csv, os, sys
def nnls(A, y, it=300):  # coordinate descent, few features
    d = len(A[0]); c = [0.0] * d
    aa = [sum(r[j] ** 2 for r in A) or 1e-9 for j in range(d)]
    for _ in range(it):
        for j in range(d):
            g = sum(r[j] * (yy - sum(r[k] * c[k] for k in range(d) if k != j)) for r, yy in zip(A, y))
            c[j] = max(0.0, g / aa[j])
    return c
D = sys.argv[1]; P0 = float(sys.argv[2]) if len(sys.argv) > 2 else 125.0; F = 1980.0
def load(n):
    p = os.path.join(D, n + ".csv")
    return [{k: float(v) for k, v in x.items()} for x in csv.DictReader(open(p))] if os.path.exists(p) else None
def wins(r, every, skip=8):
    ns = [k[7:] for k in r[0] if k.startswith("launch_")]; o = []
    for i in range(skip, len(r) - every, every):
        a, b = r[i], r[i + every]; dt = b["t"] - a["t"]
        mh = min(x["mhz"] for x in r[i:i + every + 1])
        o.append(dict(W=(b["mJ"] - a["mJ"]) / 1e3 / dt, dt=dt, ok=mh >= 0.97 * F and not any(int(x["reasons"]) & 0x84 for x in r[i:i + every + 1]),
                      x={n: [(b[f"b{c}_{n}"] - a[f"b{c}_{n}"]) / 1e6 / dt for c in range(3)] for n in ns},
                      l={n: (b[f"launch_{n}"] - a[f"launch_{n}"]) / dt for n in ns}))
    return ns, o
def solo(stem, rd):
    # rate from the other round when it exists
    for q in ((("2" if rd == "1" else "1"), rd)):
        r = load(f"{stem}_{q}")
        if r:
            n, w = wins(r, 4); t = sum(x["dt"] for x in w); W = sum(x["W"] * x["dt"] for x in w) / t
            return (W - P0) / (sum(x["l"][n[0]] * x["dt"] for x in w) / t)
CO = {"GH": dict(G="solo_G", H="solo_H"), "GH_d": dict(G="soloG750", H="solo_H"), "GL": dict(G="solo_G", H="solo_L"),
      "A4L": dict(A="soloA4", G="solo_L"), "A4H": dict(A="soloA4", H="solo_H"), "A6G": dict(A="soloA6", G="solo_G"),
      "A6G_b": dict(A="soloA6", G="soloG750"), "A6G_d": dict(A="soloA6", G="soloG750")}
def fit(ns, ws, per_tenant):
    keys = sorted({(n if per_tenant else "", c) for n in ns for c in range(3) if sum(w["x"][n][c] for w in ws) > 0.5})
    def row(w):
        return [sum(w["x"][n][c] for n in ns if per_tenant is False or n == k) for k, c in keys]
    u = [w for w in ws if w["ok"]]
    if len(u) < 4 or not keys: return keys, None, len(u)
    A = [row(w) for w in u]; y = [max(w["W"] - P0, 0) for w in u]
    c = nnls(A, y); return keys, c, len(u)
print("P0", P0)
print(f"{'arm':9s} {'W':>4s} {'unc%':>4s} truth | win1s:cls ten | win2s:cls ten | win4s:ten | ten rate per feature (2s)")
for arm, sol in CO.items():
    for rd in "12":
        r = load(f"{arm}_{rd}")
        if not r: continue
        ns, w1 = wins(r, 2)
        t = sum(w["dt"] for w in w1)
        tr = {n: sum(w["l"][n] * w["dt"] for w in w1) / t * solo(sol[n], rd) for n in ns}
        n0 = ns[0]; s = f"{arm+'_'+rd:9s} {sum(w['W']*w['dt'] for w in w1)/t:4.0f} {100*sum(w['ok'] for w in w1)/len(w1):4.0f} {100*tr[n0]/sum(tr.values()):5.1f} |"
        last = ""
        for ev, pts in ((4, (False, True)), (8, (False, True)), (16, (True,))):
            ns, ws = wins(r, ev)
            for pt in pts:
                keys, c, nu = fit(ns, ws, pt)
                if c is None: s += "   -- "; continue
                T = {n: 0.0 for n in ns}
                for (k, cl), v in zip(keys, c):
                    for n in ns:
                        if not pt or n == k:
                            T[n] += v * sum(w["x"][n][cl] * w["dt"] for w in ws)
                tt = sum(T.values()) or 1
                s += f" {100*T[n0]/tt:5.1f}"
                if pt and ev == 8: last = " ".join(f"{k or 'c'}{cl}={v:.0f}" for (k, cl), v in zip(keys, c)) + f" n={nu}"
            s += " |"
        print(s, last)
