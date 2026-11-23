#!/usr/bin/env python3
"""Offline replay of attribution estimators over S32 raw traces (src/vp_trace.py).

Truth for a co-run: each tenant's launches in the co-run x its solo dynamic J/launch from the same round and node. So the
truth is "the energy this work costs when run alone"; it is a chosen definition, not a measurement of the co-run itself.
Usage: analyze_attr.py <dir with csv>
"""
import csv, glob, os, sys

D = sys.argv[1]
CAP_BIT = 0x4 | 0x80  # NVML: SW power cap | HW power brake
WORK = {"G": "gemm", "H": "triad", "L": "gemm3000", "A": "llm"}


def load(name):
    p = os.path.join(D, name + ".csv")
    if not os.path.exists(p):
        return None
    r = list(csv.DictReader(open(p)))
    return [{k: float(v) for k, v in x.items()} for x in r]


def tenants(r):
    return [k[7:] for k in r[0] if k.startswith("launch_")]


def windows(r, every=2, skip=8):
    """Windows of every x 0.25 s: W, MHz, capped fraction and per-tenant class busy rate and launch rate."""
    out, ns = [], tenants(r)
    for i in range(skip, len(r) - every, every):
        a, b = r[i], r[i + every]
        dt = b["t"] - a["t"]
        w = {"W": (b["mJ"] - a["mJ"]) / 1000 / dt, "mhz": b["mhz"], "dt": dt,
             "cap": int(b["reasons"]) & CAP_BIT != 0, "x": {}, "l": {}}
        for n in ns:
            w["x"][n] = [max(0.0, (b[f"b{c}_{n}"] - a[f"b{c}_{n}"]) / 1e6 / dt) for c in range(3)]
            w["l"][n] = (b[f"launch_{n}"] - a[f"launch_{n}"]) / dt
        out.append(w)
    return out


def rls(ws, P0, gate=False, prior=None, ridge=0.0, lam=0.99, intercept=False):
    """Class-coefficient RLS, as in vp_unified.py. gate: no update in power-capped windows. prior: start from these
    coefficients with a tight covariance. Returns per-window attributed W {n: W}."""
    d = 4 if intercept else 3
    c = list(prior or [300.0] * 3) + ([P0] if intercept else [])
    v0 = 1e3 if prior is None else 50.0
    Pm = [[v0 if i == j else 0.0 for j in range(d)] for i in range(d)]
    ns = list(ws[0]["x"])
    ans = []
    for w in ws:
        X = [sum(w["x"][n][k] for n in ns) for k in range(3)] + ([1.0] if intercept else [])
        base = 0.0 if intercept else P0
        y = max(w["W"] - base, 0.0)
        if not (gate and w["cap"]) and sum(X[:3]) > 1e-3:
            Px = [sum(Pm[i][j] * X[j] for j in range(d)) for i in range(d)]
            den = lam + sum(X[i] * Px[i] for i in range(d))
            K = [Px[i] / den for i in range(d)]
            e = y - sum(c[i] * X[i] for i in range(d))
            c = [max(0.0, c[i] + K[i] * e) for i in range(d)]
            Pm = [[(Pm[i][j] - K[i] * Px[j]) / lam + (ridge if i == j else 0.0) for j in range(d)] for i in range(d)]
        ans.append({n: sum(c[k] * w["x"][n][k] for k in range(3)) for n in ns})
    return ans, c


def shares(ans, ws, skip=0):
    tot = {n: 0.0 for n in ans[0]}
    for a, w in list(zip(ans, ws))[skip:]:
        s = sum(a.values())
        if s > 0:
            for n in a:
                tot[n] += a[n] / s * w["W"] * w["dt"]
    t = sum(tot.values()) or 1.0
    return {n: tot[n] / t for n in tot}


def mean_w(ws):
    return sum(w["W"] * w["dt"] for w in ws) / sum(w["dt"] for w in ws)


idle0, idleA = load("idle0"), load("idleA")
P0s = {}
for nm, r in (("idle0", idle0), ("idleA", idleA)):
    if r:
        P0s[nm] = (r[-1]["mJ"] - r[0]["mJ"]) / 1000 / (r[-1]["t"] - r[0]["t"])
print("idle W", {k: round(v, 1) for k, v in P0s.items()})
P0 = P0s.get("idleA", 100.0)

# co-run name -> {log name in trace: solo arm stem}
CO = {"GH": {"G": "solo_G", "H": "solo_H"}, "GH_d": {"G": "soloG500", "H": "solo_H"},
      "GL": {"G": "solo_G", "H": "solo_L"}, "A4L": {"A": "soloA4", "G": "solo_L"}, "A4H": {"A": "soloA4", "H": "solo_H"},
      "A6G": {"A": "soloA6", "G": "solo_G"}, "A6G_b": {"A": "soloA6", "G": "soloG500"},
      "A6G_d": {"A": "soloA6", "G": "soloG500"}}

solo_J = {}  # (stem, round) -> J per launch, class coefficients
print("\n== solo: W, MHz, capped %, J/launch, busy by class, W per busy-s")
for f in sorted(glob.glob(os.path.join(D, "solo*.csv"))):
    nm = os.path.basename(f)[:-4]
    stem, rd = nm.rsplit("_", 1) if not nm.startswith("solo_") else ("_".join(nm.split("_")[:2]), nm.split("_")[2])
    r = load(nm)
    t = tenants(r)[0]
    ws = windows(r)
    if not ws:
        continue
    if stem.startswith("soloA"):  # the bench lasts about as long as the trace
        ws = [w for w in ws if sum(w["x"][t]) > 0.02] or ws
    W, secs = mean_w(ws), sum(w["dt"] for w in ws)
    lr = sum(w["l"][t] * w["dt"] for w in ws) / secs
    bz = [sum(w["x"][t][c] * w["dt"] for w in ws) / secs for c in range(3)]
    jl = (W - P0) / lr if lr > 0 else 0.0
    solo_J[(stem, rd)] = jl
    print(f"{nm:14s} {W:6.1f} W {sum(w['mhz'] for w in ws)/len(ws):5.0f} MHz cap {100*sum(w['cap'] for w in ws)/len(ws):3.0f}%  "
          f"{jl*1000:8.2f} mJ/launch  busy {bz[0]:.2f}/{bz[1]:.2f}/{bz[2]:.2f}  {(W-P0)/max(sum(bz),1e-6):6.0f} W/busy-s")

# class coefficients from the solo arms of the same round (the "calibrated prior")
prior = {}
for rd in ("1", "2"):
    cg = rh = ra = None
    for stem in ("soloG500", "solo_H", "soloA4"):
        r = load(f"{stem}_{rd}")
        if not r:
            continue
        t = tenants(r)[0]
        ws = windows(r)
        if stem == "soloA4":
            ws = [w for w in ws if sum(w["x"][t]) > 0.02] or ws
        W, secs = mean_w(ws), sum(w["dt"] for w in ws)
        bz = [sum(w["x"][t][c] * w["dt"] for w in ws) / secs for c in range(3)]
        rate = (W - P0) / max(sum(bz), 1e-6)
        if stem == "soloG500":
            cg = rate
        elif stem == "solo_H":
            rh = rate
        else:
            ra = rate
    prior[rd] = (cg, rh, ra)

print("\n== co-runs: share of first tenant (truth = launches x solo J/launch)")
print(f"{'arm':10s} {'W':>5s} {'cap%':>4s} {'truth':>6s} | {'rls':>5s} {'gate':>5s} {'icpt':>5s} {'gate+ic':>7s} {'prior':>5s} {'p+gate':>6s} | est vs truth total W")
for arm, sol in CO.items():
    for rd in ("1", "2"):
        r = load(f"{arm}_{rd}")
        if not r:
            continue
        ws = windows(r)
        ns = list(ws[0]["x"])
        secs = sum(w["dt"] for w in ws)
        tr = {}
        for n in ns:
            j = solo_J.get((sol[n], rd))
            tr[n] = sum(w["l"][n] * w["dt"] for w in ws) / secs * (j or 0.0)
        tot = sum(tr.values()) or 1.0
        n0 = ns[0]
        res = {}
        res["rls"] = shares(rls(ws, P0)[0], ws, 8)
        res["gate"] = shares(rls(ws, P0, gate=True)[0], ws, 8)
        res["icpt"] = shares(rls(ws, P0, intercept=True)[0], ws, 8)
        res["gi"] = shares(rls(ws, P0, gate=True, intercept=True)[0], ws, 8)
        cg, rh, ra = prior.get(rd, (None, None, None))
        if cg and rh and ra:
            # the third class is compute for GEMM; graphs (class 1) are LLM or triad, kept as the larger-weighted one
            pr = [300.0, rh if "H" in ns else ra, cg]
            res["prior"] = shares(rls(ws, P0, prior=pr)[0], ws, 8)
            res["pg"] = shares(rls(ws, P0, prior=pr, gate=True)[0], ws, 8)
        print(f"{arm+'_'+rd:10s} {mean_w(ws):5.0f} {100*sum(w['cap'] for w in ws)/len(ws):4.0f} {100*tr[n0]/tot:6.1f} | "
              f"{100*res['rls'][n0]:5.1f} {100*res['gate'][n0]:5.1f} {100*res['icpt'][n0]:5.1f} {100*res['gi'][n0]:7.1f} "
              f"{100*res.get('prior', {n0: 0})[n0]:5.1f} {100*res.get('pg', {n0: 0})[n0]:6.1f} | {tot:5.0f} vs {mean_w(ws)-P0:5.0f}")
