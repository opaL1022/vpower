#!/usr/bin/env python3
"""Validation gate: predict co-located cells using calib.json only, compare with data/valid/ and baselines B0, B1.
Criteria are in PREREG.md. Usage: validate.py [data/valid] [calib.json]"""
import json, re, statistics as st, sys
from cellstats import load, group
from fit import hardware, kernels
from model import Tenant, simulate, solve_stretch, FMAX, Result
from dataclasses import replace

KINDS = {"2": 20, "4": 10}
def parse(name):
    m = re.match(r"(.+)_(\d+)$", name)
    if not m: return None
    return m.group(1).split("+"), int(m.group(2))
def spec(tok):
    m = re.match(r"(\w+?)gap([\d.]+)$", tok)
    return (m.group(1), float(m.group(2))) if m else (tok, 1.0)

def predict(toks, f, cal, hw, measured_duty=None):
    """model prediction; duty is the realised duty given by the requested gap (time at solo) — same as gen_cells"""
    ks = kernels(cal); cu = 20 if len(toks) == 2 else 10
    ts = []
    for i, tok in enumerate(toks):
        k, d = spec(tok)
        ts.append(Tenant(ks[f"{k}_{cu}"], f, d))
    r = simulate(ts, hw)
    return r.rate, r.total_w, [1000 * x.k.t(f) ** -1 for x in ts], ts

def b0(toks, f, cal, hw):
    """sum of solos: no contention"""
    ks = kernels(cal); cu = 20 if len(toks) == 2 else 10
    ts = [Tenant(ks[f"{spec(x)[0]}_{cu}"], f, spec(x)[1]) for x in toks]
    solos = [simulate([t], replace(hw, cap_gbs=1e9)) for t in ts]
    p = sum(s.total_w for s in solos) - (len(ts) - 1) * (hw.a0 + hw.h0 + hw.f_w * hw.vf.phi(f))
    return [s.rate[0] for s in solos], p

def b1(toks, f, cal, hw):
    """2900 MHz solos, everything proportional to f"""
    ks = kernels(cal); cu = 20 if len(toks) == 2 else 10
    rate, p = [], 0
    for x in toks:
        k, d = spec(x)
        s = simulate([Tenant(ks[f"{k}_{cu}"], FMAX, d)], replace(hw, cap_gbs=1e9))
        rate.append(s.rate[0] * f / FMAX); p += s.total_w * f / FMAX
    return rate, p

def err(pred, real): return abs(pred / real - 1)

def main(d="data/valid", calp="calib.json"):
    cal = json.load(open(calp)); hw = hardware(cal); g = group(load(d))
    rows, P = [], []
    print("cell | tenant | real it/s (spread%) | model | B0 | B1 || real W (spread W) model B0 B1")
    for name, cs in sorted(g.items()):
        if name.startswith("cpu32") or "_gap" in name: continue
        p = parse(name)
        if not p: continue
        toks, f = p
        rate, pw, _, _ = predict(toks, f, cal, hw); r0, p0 = b0(toks, f, cal, hw); r1, p1 = b1(toks, f, cal, hw)
        real_p = st.median(c["ppt_w"] for c in cs)
        P.append((name, real_p, pw, p0, p1))
        for i, tok in enumerate(toks):
            its = [c["tenants"][i]["its"] for c in cs]
            real = st.median(its); sp = (max(its) - min(its)) / real * 100
            rows.append(dict(name=name, i=i, tok=tok, f=f, n=len(toks), real=real, model=rate[i], b0=r0[i], b1=r1[i], sp=sp))
            print(f"{name:32s} {i} {tok:12s} {real:8.1f} ({sp:4.1f}%) {rate[i]:8.1f} {r0[i]:8.1f} {r1[i]:8.1f}" + (f" || {real_p:5.1f} ({max(c['ppt_w'] for c in cs)-min(c['ppt_w'] for c in cs):.1f}) {pw:5.1f} {p0:5.1f} {p1:5.1f}" if i == 0 else ""))
    # time error = 1/rate error, the metric in PREREG
    def mape(key, sel=lambda r: True): 
        x = [err(r["real"] / r[key], 1) for r in rows if sel(r)]
        return 100 * st.mean(x)
    res = {}
    res["G1_time_mape"] = {k: mape(k) for k in ("model", "b0", "b1")}
    res["G1_by"] = {f"n={n}": {k: mape(k, lambda r: r["n"] == n) for k in ("model", "b0", "b1")} for n in (2, 4)}
    res["G1_gemm_with_triad"] = {k: mape(k, lambda r: "triad+gemm" in r["name"] and r["tok"] == "gemm") for k in ("model", "b0", "b1")}
    res["G1_except_triad_gemm"] = {k: mape(k, lambda r: "triad" not in r["name"] or "gemm" not in r["name"]) for k in ("model", "b0", "b1")}
    res["G2_power_mape"] = {k: 100 * st.mean(err(x[j], x[1]) for x in P) for j, k in ((2, "model"), (3, "b0"), (4, "b1"))}
    # G3 direction against solo at the same clock, from calibration curve
    bad = 0; tot = 0; detail = []
    for r in rows:
        slow_real = r["b0"] / r["real"] - 1; slow_model = r["b0"] / r["model"] - 1
        if slow_real > 0.10: tot += 1; ok = slow_model > 0
        elif slow_real < 0.03: tot += 1; ok = slow_model < 0.15
        else: continue
        if not ok: bad += 1; detail.append((r["name"], r["tok"], round(slow_real, 3), round(slow_model, 3)))
    res["G3_direction"] = dict(checked=tot, wrong=bad, frac=bad / max(1, tot), wrong_cells=detail)
    # slowdown magnitude table
    res["slowdowns"] = sorted({(r["name"], r["tok"], round(r["b0"] / r["real"] - 1, 3), round(r["b0"] / r["model"] - 1, 3)) for r in rows if r["f"] == 2900})
    tr = []
    for r in rows:
        if r["f"] != 1200: continue
        o = [x for x in rows if x["name"] == r["name"].replace("_1200", "_2900") and x["i"] == r["i"]]
        if o: tr.append(abs((o[0]["real"] / r["real"]) / (o[0]["model"] / r["model"]) - 1))
    res["G3_trend_max"] = max(tr); res["G3_trend_mean"] = st.mean(tr); res["G3_trend_over25"] = sum(x > 0.25 for x in tr)
    # G4 held-out duty, solo at 2000
    g4 = []
    for k in ("ffma", "triad", "gemm"):
        cs = g.get(f"{k}_gap0.5_2000")
        if not cs: continue
        ks = kernels(cal); ke = ks[f"{k}_20"]
        duty = st.median(c["tenants"][0]["its"] * ke.t(2000) / 1000 for c in cs)
        s = simulate([Tenant(ke, 2000, duty)], hw); s_nom = simulate([Tenant(ke, 2000, 1)], hw)
        real_w = st.median(c["ppt_w"] for c in cs); real_nocores = st.median(c["ppt_w"] - c["cores_w"] for c in cs)
        its = st.median(c["tenants"][0]["its"] for c in cs)
        g4.append(dict(k=k, duty=round(duty, 3), its_real=its, its_model=s.rate[0], w_real_nohost=round(real_nocores, 1), w_model_nohost=round(s.power, 1), w_real_total=round(real_w, 1), w_model_total=round(s.total_w, 1), err_w=round(s.power / real_nocores - 1, 3)))
    res["G4_gap"] = g4
    # firmware-chosen clock under CPU load vs locked curve
    cc = []
    for k in ("ffma", "gemm"):
        cs = g.get(f"cpu32_{k}_auto")
        if not cs: continue
        ke = kernels(cal)[f"{k}_20"]
        f = st.median(c["sclk_mhz"] for c in cs); its = st.median(c["tenants"][0]["its"] for c in cs)
        cc.append(dict(k=k, sclk=f, its_real=its, its_locked_curve=1000 / ke.t(f), ppt=st.median(c["ppt_w"] for c in cs), gfx=st.median(c["gfx_w"] for c in cs), cores=st.median(c["cores_w"] for c in cs)))
    res["cpu_load_auto"] = cc
    res["spread_its_median_pct"] = st.median(r["sp"] for r in rows)
    print(json.dumps(res, indent=1)); json.dump(res, open("validate.json", "w"), indent=1)
    return res
if __name__ == "__main__":
    main(*sys.argv[1:])
