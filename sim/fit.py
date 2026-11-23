#!/usr/bin/env python3
"""Calibration: solo cells -> calib.json. Uses only data/calib/. Usage: fit.py [data/calib] [calib.json]"""
import json, math, re, statistics as st, sys
from cellstats import load, group
from model import VF, FMAX

KINDS, CUS, F = ("ffma", "triad", "gemm"), (20, 10), (600, 1000, 1400, 1800, 2300, 2900)

def linfit(x, y):
    """least squares y = p + q*x -> (p, q)"""
    q = st.covariance(x, y) / st.variance(x)
    return st.mean(y) - q * st.mean(x), q

def solve(A, y):
    """Normal-equation least squares with Gaussian elimination."""
    n = len(A[0])
    M = [[sum(r[i] * r[j] for r in A) for j in range(n)] + [sum(r[i] * v for r, v in zip(A, y))] for i in range(n)]
    for i in range(n):
        p = max(range(i, n), key=lambda r: abs(M[r][i])); M[i], M[p] = M[p], M[i]
        for r in range(n):
            if r != i:
                m = M[r][i] / M[i][i]
                M[r] = [u - m * v for u, v in zip(M[r], M[i])]
    return [M[i][n] / M[i][i] for i in range(n)]

def row(d, bw, phi, ki, cu):
    """[h0, u, F, c_ffma, c_triad, c_gemm] coefficients for one solo cell at duty d"""
    r = [d, bw, d * phi, 0.0, 0.0, 0.0]; r[3 + ki] = d * cu * phi
    return r

def med(cells, f): return st.median(f(c) for c in cells)

def fit(d):
    g = group(load(d))
    out = {"kernels": {}, "spread": {}}
    # 1. time: T = a/f + b on the actual loop period (1/its) with measured sclk
    for k in KINDS:
        for cu in CUS + (40,):
            pts = [(med(g[n], lambda c: c["sclk_mhz"]), med(g[n], lambda c: 1000 / c["tenants"][0]["its"]), n)
                   for n in (f"{k}_{cu}_{f}" for f in F) if n in g]
            spread = [max(c["tenants"][0]["its"] for c in g[n]) / min(c["tenants"][0]["its"] for c in g[n]) - 1 for _, _, n in pts]
            b, a = linfit([1 / p[0] for p in pts], [p[1] for p in pts])
            res = max(abs((a / p[0] + b) / p[1] - 1) for p in pts)
            out["kernels"][f"{k}_{cu}"] = dict(name=k, cu=cu, a=a, b=b, fit_err=res, its_spread=max(spread))
    # 2. MB per iteration from duty-0.3 cells (dram counters are u16 MB/s and wrap at 65.5 GB/s; low duty stays below)
    mb = {k: med(g[f"{k}_20gap0.3_2900"] + g[f"{k}_20gap0.3_1400"],
                 lambda c: (c["dram_r"] + c["dram_w"]) / c["tenants"][0]["its"]) for k in KINDS}
    base = med(g["idle_2900"], lambda c: c["dram_r"] + c["dram_w"])
    out["mb_raw"] = mb; out["dram_idle_mbs"] = base
    mb = {k: med(g[f"{k}_20gap0.3_2900"] + g[f"{k}_20gap0.3_1400"],
                 lambda c: max(0.0, c["dram_r"] + c["dram_w"] - base) / c["tenants"][0]["its"]) for k in KINDS}
    for v in out["kernels"].values(): v["mb"] = mb[v["name"]]
    # 3. capacity: largest solo bandwidth observed
    cap = 0
    for key, v in out["kernels"].items():
        for f in F + ():
            n = f"{v['name']}_{v['cu']}_{f}"
            if n in g: cap = max(cap, v["mb"] * med(g[n], lambda c: c["tenants"][0]["its"]) / 1000)
    out["cap_gbs"] = cap
    # 4. V-f shape: best (vmin, knee) for the most core-dominated kernel, ffma_20
    pts = [(med(g[f"ffma_20_{f}"], lambda c: c["sclk_mhz"]), med(g[f"ffma_20_{f}"], lambda c: c["ppt_w"] - c["cores_w"])) for f in F]
    best = None
    for i in range(40, 101, 2):
        for knee in range(600, 2300, 100):
            vf = VF(i / 100, knee)
            p, q = linfit([vf.phi(f) for f, _ in pts], [w for _, w in pts])
            e = sum((p + q * vf.phi(f) - w) ** 2 for f, w in pts)
            if best is None or e < best[0]: best = (e, vf)
    vf = best[1]; out["vmin"], out["f_knee"], out["vf_rmse_w"] = vf.vmin, vf.f_knee, math.sqrt(best[0] / len(pts))
    # 5. power: P-cores-a0 = h0*U + u*BW + F*U*phi + c_k*cu*d*phi (linear, all solo cells incl. duty 0.75/0.3)
    a0 = st.median(c["ppt_w"] for f in F for c in g[f"idle_{f}"])
    def nogap_its(k, cu, f): return med(g[f"{k}_{cu}_{f}"], lambda c: c["tenants"][0]["its"])
    A, y, labels = [], [], []
    for ki, k in enumerate(KINDS):
        for cu in CUS:
            for f in F:
                for c in g[f"{k}_{cu}_{f}"]:
                    A.append(row(1.0, out["kernels"][f"{k}_{cu}"]["mb"] * c["tenants"][0]["its"] / 1000, vf.phi(c["sclk_mhz"]), ki, cu))
                    y.append(c["ppt_w"] - c["cores_w"] - a0); labels.append(f"{k}_{cu}_{f}")
        for f in (1400, 2900):
            for dn in (0.75, 0.3):
                for c in g[f"{k}_20gap{dn}_{f}"]:
                    its = c["tenants"][0]["its"]; d = min(1.0, its / nogap_its(k, 20, f))
                    A.append(row(d, out["kernels"][f"{k}_20"]["mb"] * its / 1000, vf.phi(c["sclk_mhz"]), ki, 20))
                    y.append(c["ppt_w"] - c["cores_w"] - a0); labels.append(f"{k}_20gap{dn}_{f}")
    sol = solve(A, y)
    out.update(a0=a0, h0=sol[0], u_w_per_gbs=sol[1], f_w=sol[2])
    for ki, k in enumerate(KINDS): out[f"c_per_cu_{k}"] = sol[3 + ki]
    for key, v in out["kernels"].items():
        v["c"] = out[f"c_per_cu_{v['name']}"] * v["cu"]
        hs = [c["cores_w"] for f in F for c in g.get(f"{key}_{f}", [])] or [c["cores_w"] for f in (1400, 2900) for c in g.get(f"{key}_{f}", [])]
        v["host_w"] = st.median(hs)
    # In-sample power residual
    res = [abs(sum(p * q for p, q in zip(r, sol)) - v) for r, v in zip(A, y)]
    out["power_fit_mean_abs_w"], out["power_fit_max_abs_w"] = st.mean(res), max(res)
    out["power_fit_mape_pct"] = 100 * st.mean(e / (v + a0 + 6) for e, v in zip(res, y))
    worst = sorted(zip(res, labels), reverse=True)[:6]; out["power_fit_worst"] = [(round(e, 1), n) for e, n in worst]
    # 40 CU was not used for this fit: out-of-sample check of the CU term
    chk = []
    for k in KINDS:
        for f in (1400, 2900):
            cs = g[f"{k}_40_{f}"]; v = out["kernels"][f"{k}_40"]
            real = med(cs, lambda c: c["ppt_w"] - c["cores_w"])
            pred = a0 + out["h0"] + out["u_w_per_gbs"] * v["mb"] * med(cs, lambda c: c["tenants"][0]["its"]) / 1000 + (out["f_w"] + v["c"]) * vf.phi(f)
            chk.append((f"{k}_40_{f}", round(real, 1), round(pred, 1)))
    out["check_40cu"] = chk
    # measurement spread: per-group PPT range
    sp = [max(c["ppt_w"] for c in cs) - min(c["ppt_w"] for c in cs) for n, cs in g.items() if not n.startswith("idle")]
    out["spread"] = dict(ppt_range_median_w=st.median(sp), ppt_range_max_w=max(sp),
                         drift_max_busy=max(abs(c["drift"]) for n, cs in g.items() if not n.startswith("idle") for c in cs))
    out["vf"] = dict(pts=pts)
    out["idle_w"] = {str(f): med(g[f"idle_{f}"], lambda c: c["ppt_w"]) for f in F}
    out["idle_sclk"] = {str(f): med(g[f"idle_{f}"], lambda c: c["sclk_mhz"]) for f in F}
    return out

def hardware(cal, **over):
    from model import Hardware
    return Hardware(vf=VF(cal["vmin"], cal["f_knee"]), cap_gbs=cal["cap_gbs"], u_w_per_gbs=cal["u_w_per_gbs"],
                    a0=cal["a0"], h0=cal["h0"], f_w=cal["f_w"], **over)

def kernels(cal):
    from model import Kernel
    return {key: Kernel(v["name"], v["cu"], v["a"], v["b"], v["mb"], v["c"], v["host_w"]) for key, v in cal["kernels"].items()}

if __name__ == "__main__":
    d = sys.argv[1] if len(sys.argv) > 1 else "data/calib"
    o = sys.argv[2] if len(sys.argv) > 2 else "calib.json"
    cal = fit(d); json.dump(cal, open(o, "w"), indent=1); print(json.dumps(cal, indent=1))
