#!/usr/bin/env python3
"""S33: online ledger vs truth (launches x solo J/launch of the same node, mean of the two solo rounds) vs RLS replayed on
the same trace. Windows: trace time > 8 s (the first probe cycle is excluded). Usage: analyze_attr4.py <dir> [P0]"""
import csv, os, sys
D = sys.argv[1]


def load(n):
    p = os.path.join(D, n + ".csv")
    return [{k: float(v) for k, v in x.items() if v != ""} for x in csv.DictReader(open(p))] if os.path.exists(p) else None


def rates(rows):
    a, b = rows[0], rows[-1]
    dt = b["t"] - a["t"]
    ns = [k[7:] for k in a if k.startswith("launch_")]
    return dict(W=(b["mJ"] - a["mJ"]) / 1e3 / dt, mhz=sum(x["mhz"] for x in rows) / len(rows), dt=dt,
                l={n: (b[f"launch_{n}"] - a[f"launch_{n}"]) / dt for n in ns})


idle = load("idleA")
P0 = float(sys.argv[2]) if len(sys.argv) > 2 else rates(idle)["W"]
print(f"idleA {P0:.1f} W")
J = {}
for stem in "soloG750 solo_H solo_L soloA4 soloA6".split():
    v = []
    for rd in "12":
        r = load(f"{stem}_{rd}")
        if r:
            q = rates(r[8:])
            n = next(iter(q["l"]))
            v.append((q["W"] - P0) / q["l"][n])
    J[stem] = sum(v) / len(v)
    print(f"{stem:9s} " + " ".join(f"{x*1e3:7.1f}" for x in v) + " mJ/launch")
CO = {"A4L": dict(A="soloA4", G="solo_L"), "A4H": dict(A="soloA4", H="solo_H"), "A6G": dict(A="soloA6", G="soloG750"),
      "GH": dict(G="soloG750", H="solo_H"), "GL": dict(G="soloG750", H="solo_L"),
      "A6GH": dict(A="soloA6", G="soloG750", H="solo_H")}


def rls_share(rows, ns):
    lam, c = 0.99, [300.0] * 3
    Pm = [[1e3 if i == j else 0.0 for j in range(3)] for i in range(3)]
    tot = {n: 0.0 for n in ns}
    for i in range(0, len(rows) - 2, 2):
        a, b = rows[i], rows[i + 2]
        dt = b["t"] - a["t"]
        x = {n: [max(0.0, (b[f"b{k}_{n}"] - a[f"b{k}_{n}"]) / 1e6 / dt) for k in range(3)] for n in ns}
        X = [sum(x[n][k] for n in ns) for k in range(3)]
        W = (b["mJ"] - a["mJ"]) / 1e3 / dt
        y = max(W - P0, 0.0)
        Px = [sum(Pm[p][q] * X[q] for q in range(3)) for p in range(3)]
        den = lam + sum(X[p] * Px[p] for p in range(3))
        if sum(X) > 1e-3:
            K = [Px[p] / den for p in range(3)]
            e = y - sum(c[p] * X[p] for p in range(3))
            c = [max(0.0, c[p] + K[p] * e) for p in range(3)]
            Pm = [[(Pm[p][q] - K[p] * Px[q]) / lam for q in range(3)] for p in range(3)]
        if a["t"] > 8:
            raw = {n: sum(c[k] * x[n][k] for k in range(3)) for n in ns}
            s = sum(raw.values())
            if s > 0:
                for n in ns:
                    tot[n] += raw[n] / s * y * dt
    t = sum(tot.values()) or 1
    return {n: 100 * tot[n] / t for n in ns}


print("\narm       W   MHz | tenant truth ledger rls | J learned vs solo (mJ/launch) | P0 ctl")
err = {"ledger": [], "rls": []}
for arm, sol in CO.items():
    for rd in "123":
        r = load(f"{arm}_{rd}")
        p = os.path.join(D, f"{arm}_{rd}.ctl.csv")
        if not r or not os.path.exists(p):
            continue
        rows = [x for x in r if x["t"] > 8]
        q = rates(rows)
        ns = list(q["l"])
        tr = {n: q["l"][n] * J[sol[n]] for n in ns}
        tt = sum(tr.values())
        c = list(csv.DictReader(open(p)))
        # the controller log shares the same clock epoch only roughly: use its last 22 s (the trace's 22 s after t = 8)
        tend = float(c[-1]["epoch"])
        t0 = float(c[0]["epoch"])
        cw = [x for x in c if float(x["t"]) > 0]
        led = {}
        for n in ns:
            led[n] = 0.0
        name = {n: next(k[4:] for k in c[0] if k.startswith("dyn_") and k[4:].startswith(n)) for n in ns}
        # map by end of run: tenants are killed right after the trace, so keep rows with activity and drop the last 1 s
        cw = cw[-46:-2] if len(cw) > 48 else cw
        for x in cw:
            for n in ns:
                led[n] += float(x["dyn_" + name[n]])
        ls = sum(led.values()) or 1
        rl = rls_share(r, ns)
        jl = " ".join(f"{n}:{1e3*float(c[-1]['j_'+name[n]]):.0f}/{1e3*J[sol[n]]:.0f}" for n in ns)
        for i, n in enumerate(ns):
            e, f = 100 * led[n] / ls, rl[n]
            t = 100 * tr[n] / tt
            err["ledger"].append(abs(e - t))
            err["rls"].append(abs(f - t))
            head = f"{arm+'_'+rd:8s} {q['W']:4.0f} {q['mhz']:4.0f}" if i == 0 else " " * 18
            tail = f"| {jl} | {float(c[-1]['P0']):.0f}" if i == 0 else ""
            print(f"{head} | {n} {t:5.1f} {e:5.1f} {f:5.1f} {tail}")
for k, v in err.items():
    if v:
        v2 = sorted(v)
        print(k, f"mean abs err {sum(v)/len(v):.1f} pp, max {v2[-1]:.1f} pp, n={len(v)}")
