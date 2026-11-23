#!/usr/bin/env python3
"""Step 4. EXPLORATORY: model v3 did not pass the per-cell gate (PREREG3); independent clocks are simulated only and were never measured.
Same power budget: shared clock + idle vs shared clock DVFS (+idle) vs independent per-partition DVFS (+idle).
Score = geomean throughput relative to the same mix at 2900 MHz, no idle. Budget = package minus CPU cores (W). Writes compare3.json."""
import itertools, json, math, statistics as st
from dataclasses import replace
from cellstats import load as load_cells, group
from fit import kernels
from model import VF
from model2 import load, Interference
import model3
from model3 import simulate3
model3.solve.__defaults__ = (40,)   # numerics only: the damped iteration has converged by 40 (checked in main)
hw, ks, I = load()
FREQS = (1200, 1400, 1600, 1800, 2000, 2300, 2600, 2900)      # the range S and P were calibrated over
GAPS = (0, 0.05, 0.1, 0.15, 0.25, 0.35, 0.5, 0.75, 1, 1.5, 2, 3, 4)   # gap in units of the kernel's solo time at its clock (fine: a coarse grid penalises idle)
COARSE = (0, 0.25, 0.5, 1, 2, 4)                                      # sensitivity sweeps only
MIX = ["ffma+triad", "ffma+gemm", "ffma+g2k", "triad+gemm", "triad+g2k", "gemm+g2k", "gemm+gemm", "triad+triad", "ffma+ffma"]
BUD = (0.9, 0.75, 0.6, 0.45)
LOW = 2000

class Off:
    """No interference at all: what independent DVFS would gain if cache and DRAM were not shared."""
    def pressure(self, k, f): return 0.0
    def slowdown(self, k, f, p): return 1.0

# ---- residuals from the fresh PREREG3 data only
def band(f): return "low" if f < LOW else "high"
def residuals():
    tenant, power = {}, {}
    for name, cs in group(load_cells("data/diag/v3")).items():
        toks, f = name.rsplit("_", 1); f = int(f); n, g = [], []
        for t in toks.split("+"):
            a, b = t.split("@"); n.append(a); g.append(int(b) / 1000)
        if len(n) != 2: continue      # solo idle is a known out-of-spec class and never occurs in a two-tenant comparison
        r, p, h, *_ = simulate3(n, [f, f], g, hw, ks, I)
        power.setdefault(("+".join(sorted(n)), band(f)), []).append(st.median(c["ppt_w"] - c["cores_w"] for c in cs) / p)
        for i in range(2):
            tenant.setdefault((n[i], n[1 - i], band(f)), []).append(st.median(c["tenants"][i]["its"] for c in cs) / r[i])
    return tenant, power
TR, PR = residuals()
def anchor_residuals():
    """ffma+ffma was not in PREREG3. Use the anchor run (also never fitted), labelled in the README."""
    cells = group(load_cells("data/diag/a1")); out = 0
    for name, cs in cells.items():
        if not name.startswith("ffma+ffma_"): continue
        arm = name.split("_")[1]
        if arm.startswith("dvfs"): f = int(arm[4:]); g = [0, 0]
        else: f = 2900; g = [ks["ffma"].t(2900) * (1 / float(arm[4:]) - 1)] * 2
        r, p, h, *_ = simulate3(["ffma", "ffma"], [f, f], g, hw, ks, I)
        PR.setdefault(("ffma+ffma", band(f)), []).append(st.median(c["ppt_w"] - c["cores_w"] for c in cs) / p)
        for i in range(2): TR.setdefault(("ffma", "ffma", band(f)), []).append(st.median(c["tenants"][i]["its"] for c in cs) / r[i])
anchor_residuals()
ALL_T = [x for v in TR.values() for x in v]; ALL_P = [x for v in PR.values() for x in v]
def rng(table, key, pool):
    v = table.get(key)
    return (min(pool), max(pool), True) if not v else (min(v), max(v), False)   # no data for this group: worst of everything, flagged

# ---- enumerate
def candidates(names, h, inter, policy, freqs=FREQS):
    n = len(names)
    if policy == "idle": grid = [((2900,) * n, c) for c in itertools.product(GAPS, repeat=n)]
    elif policy == "shared_dvfs": grid = [((f,) * n, (0,) * n) for f in freqs]
    elif policy == "shared_dvfs_idle": grid = [((f,) * n, c) for f in freqs for c in itertools.product(GAPS, repeat=n)]
    else: grid = [(fs, c) for fs in itertools.product(freqs, repeat=n) for c in itertools.product(GAPS, repeat=n)]
    out = []
    for fs, gs in grid:
        g = [x * ks_of(names[i]).t(fs[i]) for i, x in enumerate(gs)]
        r, p, *_ = simulate3(list(names), list(fs), g, h, KS, inter, independent=policy == "independent")
        out.append((fs, gs, r, p))
    return out
KS = ks
def ks_of(n): return KS[n]

def score(r, ref): return math.exp(sum(math.log(max(a / b, 1e-9)) for a, b in zip(r, ref)) / len(r))
def best(cands, ref, budget, accept=None):
    b = None
    for fs, gs, r, p in cands:
        if p <= budget and (accept is None or accept([a / x for a, x in zip(r, ref)])):
            s = score(r, ref)
            if b is None or s > b[0]: b = (s, fs, gs, p, [round(x / y, 3) for x, y in zip(r, ref)])
    return b
def bounded(cands, ref, budget, names, accept=None):
    """(pessimistic, optimistic) score using the residual ranges of each candidate's own clocks; fallback flag.
    The budget is a fraction of the REAL reference power, so it is scaled by the pair's median residual at high clock."""
    lo, hi, fb = None, None, False
    pair = "+".join(sorted(names))
    v = PR.get((pair, "high"))
    budget = budget * (st.median(v) if v else 1.0)
    for fs, gs, r, p in cands:
        if accept and not accept([a / b for a, b in zip(r, ref)]): continue
        pl, ph, f0 = rng(PR, (pair, band(max(fs))), ALL_P); fb = fb or f0
        tl, th = [], []
        for i in range(len(names)):
            a, b, f1 = rng(TR, (names[i], names[1 - i], band(fs[i])), ALL_T); fb = fb or f1
            tl.append(r[i] * a); th.append(r[i] * b)
        if p * ph <= budget: lo = max(lo or 0, score(tl, ref))
        if p * pl <= budget: hi = max(hi or 0, score(th, ref))
    return lo, hi, fb

def flag(choice, names):
    """Known out-of-spec region of PREREG3: co-location near 1400 MHz with gemm/g2k."""
    if not choice: return False
    return any(f < LOW for f in choice[1]) and any(n in ("gemm", "g2k") for n in names)

def verdict(lo, hi):
    if lo is None or hi is None: return "無法判定"
    return "無法區分" if lo <= 0 <= hi else ("較好" if lo > 0 else "較差")

def run_mix(m, h=hw, inter=I, fracs=BUD, freqs=FREQS, want_band=True):
    names = m.split("+")
    r0, p0, *_ = simulate3(names, [2900] * len(names), [0] * len(names), hw, KS, inter)
    C = {p: candidates(names, h, inter, p, freqs) for p in ("idle", "shared_dvfs", "shared_dvfs_idle", "independent")}
    rows = []
    for fr in fracs:
        b = fr * p0; row = dict(mix=m, frac=fr, budget_w=round(b, 1), ref_w=round(p0, 1))
        for p, c in C.items():
            x = best(c, r0, b)
            row[p] = None if x is None else dict(score=round(x[0], 3), freqs=x[1], gaps=x[2], power=round(x[3], 1), norm=x[4])
            if want_band:
                lo, hi, fb = bounded(c, r0, b, names)
                row[p + "_band"] = (lo and round(lo, 3), hi and round(hi, 3)); row["fallback"] = row.get("fallback", False) or fb
        def g(a, bb):
            if not row[a] or not row[bb]: return None
            return round(100 * (row[a]["score"] / row[bb]["score"] - 1), 1)
        for key, a, bb in (("indep_vs_shared", "independent", "shared_dvfs_idle"), ("indep_vs_idle", "independent", "idle"), ("shared_vs_idle", "shared_dvfs", "idle")):
            row[key] = g(a, bb)
            if want_band:
                la, ha = row[a + "_band"]; lb, hb = row[bb + "_band"]
                lo = None if not (la and hb) else round(100 * (la / hb - 1), 1); hi = None if not (ha and lb) else round(100 * (ha / lb - 1), 1)
                row[key + "_band"] = (lo, hi); row[key + "_verdict"] = verdict(lo, hi)
        row["flag_low_freq"] = flag(row["independent"] and (row["independent"]["score"], row["independent"]["freqs"]), names)
        rows.append(row)
    return rows

def protect_rows():
    """Latency protection: tenant 0 keeps >=95% of its reference throughput; score = what the neighbour keeps."""
    rows = []
    acc = lambda n: n[0] >= 0.95
    for m in ("ffma+gemm", "gemm+ffma", "ffma+triad", "triad+ffma", "gemm+triad", "triad+gemm", "ffma+ffma", "gemm+gemm"):
        names = m.split("+"); r0, p0, *_ = simulate3(names, [2900, 2900], [0, 0], hw, KS, I)
        C = {p: candidates(names, hw, I, p) for p in ("idle", "shared_dvfs_idle", "independent")}
        for fr in (0.9, 0.75, 0.6):
            row = dict(mix=m, frac=fr, budget_w=round(fr * p0, 1))
            for p, c in C.items():
                x = best(c, r0, fr * p0, acc)
                row[p] = None if x is None else dict(victim=x[4][0], neighbour=x[4][1], freqs=x[1], gaps=x[2])
                lo, hi, _ = bounded(c, r0, fr * p0, names, acc); row[p + "_band"] = (lo and round(lo, 3), hi and round(hi, 3))
            rows.append(row)
    return rows

def stats(rows, key):
    x = [r[key] for r in rows if r.get(key) is not None]
    return dict(n=len(x), mean=round(st.mean(x), 1), min=min(x), max=max(x), median=round(st.median(x), 1)) if x else None

def main():
    # convergence check for the numeric shortcut
    a = simulate3(["triad", "gemm"], [1800, 2600], [0.5, 0], hw, ks, I)[0]
    model3.solve.__defaults__ = (200,); b = simulate3(["triad", "gemm"], [1800, 2600], [0.5, 0], hw, ks, I)[0]; model3.solve.__defaults__ = (40,)
    assert max(abs(x / y - 1) for x, y in zip(a, b)) < 1e-6
    out = dict(label="EXPLORATORY: model failed PREREG3 per-cell gate; independent clocks never measured; no extrapolation to H200")
    base = []
    for m in MIX: base += run_mix(m)
    out["base"] = base
    # same, not using any clock below 2000 MHz (avoids the known out-of-spec low-frequency region)
    out["high_only"] = [r for m in MIX for r in run_mix(m, freqs=(2000, 2300, 2600, 2900))]
    out["protect"] = protect_rows()
    # interference split
    off = []
    for m in MIX: off += run_mix(m, inter=Off(), want_band=False)
    out["no_interference"] = off
    split = []
    for m in MIX:
        names = m.split("+")
        r = simulate3(names, [2900, 2900], [0, 0], hw, ks, I)[0]; s = [simulate3([n], [2900], [0], hw, ks, I)[0][0] for n in names]
        split.append(dict(mix=m, interference_left=round(score(r, s), 3), per_tenant=[round(a / b, 3) for a, b in zip(r, s)]))
    out["interference_loss"] = split
    # sensitivity (no bands: model only), budgets 0.75 and 0.45, coarse idle grid to keep the sweep tractable
    global GAPS
    fine = GAPS; GAPS = COARSE
    sens = {}
    def add(name, h=hw):
        rr = [r for m in MIX for r in run_mix(m, h=h, fracs=(0.75, 0.45), want_band=False)]
        sens[name] = dict(indep_vs_shared=stats(rr, "indep_vs_shared"), indep_vs_idle=stats(rr, "indep_vs_idle"))
    add("基準")
    add("F 按 CU 分攤", replace(hw, f_split=True))
    for nm, vf in (("V 不變（無電壓好處）", VF(1.0, 600)), ("V 0.8、knee 2000", VF(0.8, 2000)), ("V 線性 0.64 起自 600", VF(0.64, 600)), ("V 0.5、knee 1400", VF(0.5, 1400))):
        add(nm, replace(hw, vf=vf))
    for nm, o in (("穩壓器 90%", dict(vr_eff=.9)), ("穩壓器 82%", dict(vr_eff=.82)), ("穩壓器 76%", dict(vr_eff=.76)), ("跨時脈域 +2%", dict(xing=.02)),
                  ("跨時脈域 +5%", dict(xing=.05)), ("跨時脈域 +10%", dict(xing=.1)), ("調頻損失 1%", dict(retune_loss=.01)), ("調頻損失 5%", dict(retune_loss=.05)),
                  ("合計 82%/5%/1%", dict(vr_eff=.82, xing=.05, retune_loss=.01)), ("合計 76%/10%/5%", dict(vr_eff=.76, xing=.1, retune_loss=.05))):
        add(nm, replace(hw, **o))
    out["sensitivity"] = sens
    # 4 partitions: reference only. 10-CU solo curves with pressure curves measured at 20 CU (not calibrated, not validated)
    global KS
    cal = json.load(open("calib.json")); K10 = {n: kernels(cal)[f"{n}_10"] for n in ("ffma", "triad", "gemm")}
    keep = KS, GAPS; KS, GAPS = K10, (0, 1)
    four = []
    for m in ("ffma+triad+gemm+ffma", "triad+triad+ffma+ffma", "gemm+gemm+ffma+ffma", "ffma+ffma+ffma+ffma"):
        four += run_mix(m, fracs=(0.75, 0.45), freqs=(1200, 1800, 2300, 2900), want_band=False)
    KS, GAPS = keep
    out["four_partitions_reference"] = four
    json.dump(out, open("compare3.json", "w"), indent=1, ensure_ascii=False)
    print("# base: mix frac | score idle shared+idle indep | indep/shared % band verdict | shared/idle % band | flags")
    for r in base:
        sc = lambda p: r[p]["score"] if r[p] else None
        print(f"{r['mix']:12s} {r['frac']:.2f} {r['budget_w']:5.1f}W | {sc('idle')} {sc('shared_dvfs_idle')} {sc('independent')} | {r['indep_vs_shared']} {r['indep_vs_shared_band']} {r['indep_vs_shared_verdict']} | {r['shared_vs_idle']} {r['shared_vs_idle_band']} {r['shared_vs_idle_verdict']} | low={r['flag_low_freq']} fb={r['fallback']} ind={r['independent'] and (r['independent']['freqs'], r['independent']['gaps'], r['independent']['norm'])}")
    print("# protect")
    for r in out["protect"]:
        print(r["mix"], r["frac"], r["budget_w"], *[f"{p}={r[p] and (r[p]['victim'], r[p]['neighbour'], r[p]['freqs'])} band={r[p+'_band']}" for p in ("idle", "shared_dvfs_idle", "independent")])
    print("# high-only (f>=2000)")
    for r in out["high_only"]: print(r["mix"], r["frac"], r["indep_vs_shared"], r["indep_vs_shared_band"], r["indep_vs_shared_verdict"])
    print("# no interference"); 
    for r in off: print(r["mix"], r["frac"], "indep/shared", r["indep_vs_shared"], "indep/idle", r["indep_vs_idle"])
    print("# interference loss", split)
    print("# sensitivity"); 
    for k, v in sens.items(): print(k, v)
    print("# four (reference)")
    for r in four: print(r["mix"], r["frac"], "indep/shared", r["indep_vs_shared"], "indep/idle", r["indep_vs_idle"], r["independent"] and r["independent"]["freqs"])

if __name__ == "__main__":
    main()
