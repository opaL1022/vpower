#!/usr/bin/env python3
"""vPower unified controller: one control law, the decision signal is the only variable.

Same for every mode: period, AIMD constants (throttle vf *= 0.95, release vf += 30), floor, GPU-side actuator (shim14
vf_milli), attribution (RLS over kernel classes) and signal windows. Modes differ only in decide():
  none   : log only
  perf   : the tenant furthest beyond its SLO gets every other tenant throttled (needs tenant metric + SLO)
  power  : under clock loss, a tenant whose share of dynamic power exceeds 1/n + margin is throttled (black-box)
  hybrid : someone violates its SLO AND the clock is lost -> throttle other tenants that exceed their power share
  budget : total power over --budget W -> throttle tenants above their share and without burst credit (all if none)
With --credit_s > 0 a tenant below its share earns credit (J, capped at credit_s x share) and spends it above the share.
--attr ledger (S33): a tenant's power = launches/s x its J/launch. J/launch of a tenant is learned while the other tenants
are held (tenants with a URL are latency-sensitive and never held; a batch tenant next to one is learned from the residual
at vf --dip_vf). Capped windows never update it. P0 is integrated after draining every tenant at start.
Usage: vp_unified2.py --mode hybrid --tenant A=http://host:p/metrics:SLO_ms --tenant G --floor 500 --log out.csv
A tenant without URL has no SLO (batch). --selftest checks decide() and exits.
"""
import argparse, collections, ctypes, mmap, os, signal, sys, time, urllib.request

THROTTLE, RELEASE, HOLD = 1, -1, 0


def decide(mode, names, v, frac, contended, slo_margin=0.1, power_margin=0.05, credit=None, all_if_none=True):
    """v: name -> p90/SLO (only tenants with a fresh signal); frac: name -> share of dynamic power."""
    act = {n: RELEASE for n in names}
    if mode == "none":
        return {n: HOLD for n in names}
    over = {n: frac.get(n, 0.0) > 1.0 / len(names) + power_margin for n in names}
    if mode == "budget":
        if contended is None:  # within the hysteresis band
            return {n: HOLD for n in names}
        if not contended:
            return act
        who = [n for n in names if over[n] and not (credit and credit.get(n, 0.0) > 0)]
        if not who:  # nobody clearly over its share: everybody, or (S31) only the largest consumer
            who = names if all_if_none or not frac else [max(names, key=lambda n: frac.get(n, 0.0))]
        for n in who:
            act[n] = THROTTLE
        return act
    if mode == "power":
        for n in names:
            if contended and over[n]:
                act[n] = THROTTLE
        return act
    worst = max(v, key=v.get) if v else None
    violated = worst is not None and v[worst] > 1.0
    if mode == "perf":
        if not violated:
            return act if (not v or max(v.values()) < 0.8) else {n: HOLD for n in names}
        others = [n for n in names if n != worst]
        if all(v[worst] - v.get(o, 0.0) > slo_margin for o in others):
            for o in others:
                act[o] = THROTTLE
            return act
        return {n: HOLD for n in names}
    if mode == "hybrid":
        if violated and contended:
            for n in names:
                if n != worst and over[n]:
                    act[n] = THROTTLE
        return act
    raise ValueError(mode)


def batch_first(act, names, prot, vf, floor):
    """Move throttling from latency-sensitive tenants to the batch tenants that still have room."""
    room = [n for n in names if n not in prot and vf[n] > floor]
    if room and any(act[n] == THROTTLE for n in prot):
        act = dict(act)
        for n in prot:
            act[n] = RELEASE
        for n in room:
            act[n] = THROTTLE
    return act


def model_ratio(mine, others, budget, P0):
    """vf multiplier for the throttled tenants: power is about linear in vf, so give them what the budget leaves."""
    if mine <= 0:
        return 0.95
    return max(0.5, min(1.0, (budget - P0 - others) / mine))


def selftest():
    n = ["A", "B"]
    a = batch_first({"A": THROTTLE, "B": RELEASE}, n, ["A"], {"A": 900, "B": 600}, 250)
    assert a["A"] == RELEASE and a["B"] == THROTTLE
    a = batch_first({"A": THROTTLE, "B": RELEASE}, n, ["A"], {"A": 900, "B": 250}, 250)
    assert a["A"] == THROTTLE
    assert abs(model_ratio(330, 170, 500, 100) - 230 / 330) < 1e-9
    assert model_ratio(330, 500, 500, 100) == 0.5 and model_ratio(100, 0, 500, 100) == 1.0 and model_ratio(0, 0, 500, 100) == 0.95
    # A self-overloaded, B innocent and light: perf blames B, power/hybrid must not touch B
    a = decide("perf", n, {"A": 2.0, "B": 0.9}, {"A": 0.75, "B": 0.25}, True)
    assert a["B"] == THROTTLE and a["A"] == RELEASE
    a = decide("hybrid", n, {"A": 2.0, "B": 0.9}, {"A": 0.75, "B": 0.25}, True)
    assert a["B"] == RELEASE and a["A"] == RELEASE
    a = decide("power", n, {}, {"A": 0.75, "B": 0.25}, True)
    assert a["A"] == THROTTLE and a["B"] == RELEASE
    # symmetric: nobody exceeds its share
    for m in ("power", "hybrid"):
        a = decide(m, n, {"A": 2.0, "B": 1.9}, {"A": 0.5, "B": 0.5}, True)
        assert a["A"] == RELEASE and a["B"] == RELEASE, m
    # A hurt by a power-hungry batch tenant G without SLO
    n2 = ["A", "G"]
    a = decide("hybrid", n2, {"A": 2.0}, {"A": 0.2, "G": 0.8}, True)
    assert a["G"] == THROTTLE and a["A"] == RELEASE
    a = decide("perf", n2, {"A": 2.0}, {"A": 0.2, "G": 0.8}, True)
    assert a["G"] == THROTTLE
    # victim slow but no clock loss: hybrid does nothing, perf still throttles
    a = decide("hybrid", n2, {"A": 2.0}, {"A": 0.2, "G": 0.8}, False)
    assert a["G"] == RELEASE
    # within SLO band: perf holds, below 0.8 releases
    assert decide("perf", n, {"A": 0.9, "B": 0.5}, {}, False)["B"] == HOLD
    assert decide("perf", n, {"A": 0.5, "B": 0.5}, {}, False)["B"] == RELEASE
    assert decide("none", n, {"A": 9.0}, {"A": 1.0}, True)["A"] == HOLD
    # budget: over-budget tenant throttled unless it holds credit; nobody over share -> everybody; band -> hold
    a = decide("budget", n, {}, {"A": 0.8, "B": 0.2}, True)
    assert a["A"] == THROTTLE and a["B"] == RELEASE
    a = decide("budget", n, {}, {"A": 0.8, "B": 0.2}, True, credit={"A": 5.0})
    assert a["A"] == THROTTLE and a["B"] == THROTTLE
    a = decide("budget", n, {}, {"A": 0.5, "B": 0.5}, True)
    assert a["A"] == THROTTLE and a["B"] == THROTTLE
    assert decide("budget", n, {}, {"A": 0.8, "B": 0.2}, None)["A"] == HOLD
    a = decide("budget", n, {}, {"A": 0.52, "B": 0.48}, True, all_if_none=False)
    assert a["A"] == THROTTLE and a["B"] == RELEASE
    assert decide("budget", n, {}, {"A": 0.8, "B": 0.2}, False)["A"] == RELEASE
    print("selftest ok")


if "--selftest" in sys.argv:
    selftest()
    sys.exit(0)

import pynvml  # noqa: E402


class VpKernel(ctypes.Structure):
    _fields_ = [("name", ctypes.c_char * 96), ("count", ctypes.c_uint64)]


class GtEnt(ctypes.Structure):
    _fields_ = [("key", ctypes.c_uint64), ("ms", ctypes.c_float), ("pad", ctypes.c_float), ("t", ctypes.c_double)]


class VpShm(ctypes.Structure):  # src/vp_shm14.h
    _fields_ = [("magic", ctypes.c_uint32), ("pid", ctypes.c_int32), ("launches", ctypes.c_uint64),
                ("nk", ctypes.c_uint32), ("k", VpKernel * 64), ("eff_mhz_last", ctypes.c_double),
                ("eff_mhz_sum", ctypes.c_double), ("probe_count", ctypes.c_uint64), ("bw_gbs_last", ctypes.c_double),
                ("bw_gbs_sum", ctypes.c_double), ("bw_count", ctypes.c_uint64), ("pace_us", ctypes.c_uint32),
                ("pause", ctypes.c_uint32), ("pace_cls", ctypes.c_uint32 * 4), ("gt_head", ctypes.c_uint64),
                ("gt", GtEnt * 512), ("duty_pct", ctypes.c_uint32), ("duty_period_us", ctypes.c_uint32),
                ("vf_milli", ctypes.c_uint32), ("vdv_spins", ctypes.c_uint32), ("busy_us", ctypes.c_uint64),
                ("busy_cls_us", ctypes.c_uint64 * 3)]


def attach(name):
    p = f"/dev/shm/vp_{name}"
    t0 = time.time()
    while not (os.path.exists(p) and os.path.getsize(p) >= ctypes.sizeof(VpShm)):
        if time.time() - t0 > 120:
            raise SystemExit(f"no shm {p}")
        time.sleep(0.1)
    return VpShm.from_buffer(mmap.mmap(os.open(p, os.O_RDWR), ctypes.sizeof(VpShm)))


def hist(url):
    b = collections.Counter()
    with urllib.request.urlopen(url, timeout=2) as r:
        for line in r.read().decode().splitlines():
            if line.startswith("sglang:time_to_first_token_seconds_bucket"):
                le = line.split('le="')[1].split('"')[0]
                b[float("inf") if le == "+Inf" else float(le)] += float(line.rsplit(" ", 1)[1])
    return b


def quant(d, p):
    tot = d.get(float("inf"), 0.0)
    if tot <= 0:
        return None, 0
    for le in sorted(d):
        if d[le] >= p * tot:
            return le, int(tot)
    return None, 0


ap = argparse.ArgumentParser()
ap.add_argument("--mode", required=True, choices=["none", "perf", "power", "hybrid", "budget"])
ap.add_argument("--tenant", action="append", required=True)
ap.add_argument("--period", type=float, default=0.5)
ap.add_argument("--slo_window", type=float, default=2.0)
ap.add_argument("--min_n", type=int, default=3)
ap.add_argument("--loss", type=float, default=0.03)
ap.add_argument("--floor", type=int, default=500)
ap.add_argument("--budget", type=float, default=0)
ap.add_argument("--credit_s", type=float, default=0)
ap.add_argument("--largest_only", type=int, default=0, help="budget mode: nobody over share -> throttle only the largest")
ap.add_argument("--uniform", type=int, default=0, help="budget mode: no attribution, every tenant is throttled")
ap.add_argument("--attr", default="rls", choices=["rls", "ledger"])
ap.add_argument("--law", default="aimd", choices=["aimd", "model"], help="model: throttled tenants jump to what the budget leaves them")
ap.add_argument("--batch_first", type=int, default=0, help="budget mode: tenants with a URL are throttled only when all batch tenants are at the floor")
ap.add_argument("--probe_s", type=float, default=60.0)
ap.add_argument("--hold_s", type=float, default=4.0)
ap.add_argument("--settle_s", type=float, default=1.0)
ap.add_argument("--dip_s", type=float, default=5.0)
ap.add_argument("--dip_vf", type=int, default=500)
ap.add_argument("--protect", type=int, default=0, help="budget mode: tenants with a URL are never throttled")
ap.add_argument("--log", default="")
ap.add_argument("--secs", type=float, default=600)
a = ap.parse_args()

names, url, slo = [], {}, {}
for spec in a.tenant:
    if "=" in spec:
        n, rest = spec.split("=", 1)
        u, s = rest.rsplit(":", 1)
        url[n], slo[n] = u, float(s) / 1000.0
    else:
        n = spec
    names.append(n)
shm = {n: attach(n) for n in names}
pynvml.nvmlInit()
h = pynvml.nvmlDeviceGetHandleByIndex(0)
fmax = pynvml.nvmlDeviceGetMaxClockInfo(h, pynvml.NVML_CLOCK_SM)


def energy():
    return pynvml.nvmlDeviceGetTotalEnergyConsumption(h)


vf = {n: 1000 for n in names}
for n in names:
    shm[n].vf_milli = 0
    shm[n].pause = 1
def launches_busy():
    return sum(shm[n].launches for n in names)


if a.attr == "ledger" or a.law == "model":  # drain: wait until no tenant issues anything for 0.3 s, at most 2 s
    tq = time.time()
    last, tl = launches_busy(), time.time()
    while time.time() - tq < 2.0 and time.time() - tl < 0.3:
        time.sleep(0.02)
        if launches_busy() != last:
            last, tl = launches_busy(), time.time()
    time.sleep(0.2)
    e0, t0 = energy(), time.time()
    time.sleep(1.0)
else:
    time.sleep(0.15)
    e0, t0 = energy(), time.time()
    time.sleep(0.25)
P0 = (energy() - e0) / 1000.0 / (time.time() - t0)
for n in names:
    shm[n].pause = 0

lam = 0.99
c = [300.0, 300.0, 300.0]  # W per busy-second: other / bandwidth / compute
Pm = [[1e3 if i == j else 0.0 for j in range(3)] for i in range(3)]
prev = {n: [shm[n].busy_cls_us[k] for k in range(3)] for n in names}
dyn_s = {n: 0.0 for n in names}
prevl = {n: shm[n].launches for n in names}
J = {}  # J/launch
res_n, res_d = {n: 0.0 for n in names}, {n: 0.0 for n in names}  # residual learning: ratio of decayed sums
held = [n for n in names if n not in url]
next_probe = time.time() + 3.0
JMAX = 50.0


def learn(n, W, lrate):
    if lrate >= 10.0 and W > 0:
        r = min(W / lrate, JMAX)
        J[n] = r if n not in J else 0.5 * J[n] + 0.5 * r
        res_n[n], res_d[n] = 0.0, 0.0  # the direct sample restarts the residual sums


def measure(secs):
    """W over dyn and launches/s over secs, after settle (issued launches lead the energy while the queue refills)."""
    settle = a.settle_s
    time.sleep(settle)
    e1, t1 = energy(), time.time()
    l1 = {n: shm[n].launches for n in names}
    mh1 = []
    while time.time() - t1 < secs - settle:
        mh1.append(pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_SM))
        time.sleep(0.02)
    d1 = time.time() - t1
    return max((energy() - e1) / 1000.0 / d1 - P0, 0.0), {n: (shm[n].launches - l1[n]) / d1 for n in names}, sum(mh1) / max(len(mh1), 1)


def probe_cycle():
    """Protected tenants keep running. No protected tenant: each tenant alone at dip_vf. Else: all batch held -> protected
    tenant(s) alone; then each batch tenant at dip_vf next to them, by residual."""
    prot = [n for n in names if n in url]
    saved = {n: shm[n].vf_milli for n in names}
    for n in names:
        shm[n].vf_milli = 0
    if prot:
        for n in held:
            shm[n].pause = 1
        y1, l1, _ = measure(a.hold_s)
        act = [n for n in prot if l1[n] >= 10.0]
        if len(act) == 1:
            learn(act[0], y1, l1[act[0]])
    for n in held:
        for o in held:
            shm[o].pause = 0 if o == n else 1
        shm[n].vf_milli = a.dip_vf
        y1, l1, mh1 = measure(a.dip_s if prot else a.hold_s)
        shm[n].vf_milli = 0
        others = sum(J.get(p, 0.0) * l1[p] for p in prot)
        if mh1 >= 0.95 * fmax and all(p in J or l1[p] < 10.0 for p in prot):
            learn(n, y1 - others, l1[n])
    for n in names:
        shm[n].pause = 0
        shm[n].vf_milli = saved[n]


P_s = None
credit = {n: 0.0 for n in names}
hq = {n: collections.deque() for n in url}
log = open(a.log, "w", buffering=1) if a.log else None
if log:
    log.write("epoch,t,P,P0,probe,mhz,contended," + ",".join(f"dyn_{n},v_{n},vf_{n},credit_{n},j_{n}" for n in names) + "\n")

stop = []
signal.signal(signal.SIGTERM, lambda *_: stop.append(1))  # the job kills us between arms: vf_milli must not stay set
t_start = time.time()
while not stop and time.time() - t_start < a.secs:
    e0, t0, mh = energy(), time.time(), []
    while time.time() - t0 < a.period:
        mh.append(pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_SM))
        time.sleep(0.02)
    dt = max(time.time() - t0, 1e-3)
    P = (energy() - e0) / 1000.0 / dt
    mhz = sum(mh) / len(mh)
    contended = mhz < (1.0 - a.loss) * fmax
    # attribution by kernel class, coefficients shared by all tenants
    xt = {}
    lt = {n: (shm[n].launches - prevl[n]) / dt for n in names}
    prevl = {n: shm[n].launches for n in names}
    for n in names:
        cur = [shm[n].busy_cls_us[k] for k in range(3)]
        xt[n] = [max(0.0, (cur[k] - prev[n][k]) / 1e6 / dt) for k in range(3)]
        prev[n] = cur
    X = [sum(xt[n][k] for n in names) for k in range(3)]
    y = max(P - P0, 0.0)
    Px = [sum(Pm[i][j] * X[j] for j in range(3)) for i in range(3)]
    den = lam + sum(X[i] * Px[i] for i in range(3))
    if den > 1e-9 and sum(X) > 1e-3:
        K = [Px[i] / den for i in range(3)]
        err = y - sum(c[i] * X[i] for i in range(3))
        c[:] = [max(0.0, c[i] + K[i] * err) for i in range(3)]
        Pm[:] = [[(Pm[i][j] - K[i] * Px[j]) / lam for j in range(3)] for i in range(3)]
    raw = {n: sum(c[k] * xt[n][k] for k in range(3)) for n in names}
    probed = 0
    if a.attr == "ledger":
        if mhz >= (1.0 - a.loss) * fmax:  # below the cap: batch tenants from the residual, anyone when it runs alone
            act_now = [n for n in names if lt[n] >= 10.0]
            for n in act_now:
                rest = [o for o in act_now if o != n]
                if (n in held or not rest) and all(o in J for o in rest):
                    res_n[n] = 0.98 * res_n[n] + (y - sum(J[o] * lt[o] for o in rest)) * dt
                    res_d[n] = 0.98 * res_d[n] + lt[n] * dt
                    if res_d[n] * J.get(n, 1.0) > 20.0 and res_n[n] > 0:  # at least ~20 J of evidence
                        J[n] = min(res_n[n] / res_d[n], JMAX)
        if time.time() >= next_probe:
            if sum(lt[n] >= 10.0 for n in names) >= 2:
                probe_cycle()
                unknown = any(n not in J for n in names)
                probed = 1
                prevl = {n: shm[n].launches for n in names}
                for n in names:
                    prev[n] = [shm[n].busy_cls_us[k] for k in range(3)]
                next_probe = time.time() + (5.0 if unknown else a.probe_s)  # a tenant that was idle at the first cycle
        if all(n in J or lt[n] < 10.0 for n in names):
            raw = {n: J.get(n, 0.0) * lt[n] for n in names}
    tr = sum(raw.values())
    for n in names:
        d = y * raw[n] / tr if tr > 0 else y / len(names)
        dyn_s[n] = d if dyn_s[n] == 0 else 0.7 * dyn_s[n] + 0.3 * d
    tot = sum(dyn_s.values())
    frac = {n: dyn_s[n] / tot if tot > 0 else 0.0 for n in names}
    # latency signal: TTFT p90 over the last slo_window seconds
    v, now = {}, time.time()
    for n in url:
        try:
            cur = hist(url[n])
        except Exception:
            continue
        hq[n].append((now, cur))
        while len(hq[n]) > 1 and now - hq[n][0][0] > a.slo_window:
            hq[n].popleft()
        old = hq[n][0][1]
        p90, cnt = quant({k: cur[k] - old.get(k, 0.0) for k in cur}, 0.9)
        if p90 is not None and cnt >= a.min_n:
            v[n] = p90 / slo[n]
    P_s = P if P_s is None else 0.7 * P_s + 0.3 * P
    if a.mode == "budget":  # EWMA ~1.5 s; band of 3 % below the budget holds
        contended = True if P_s > a.budget else (None if P_s > 0.97 * a.budget else False)
    if a.credit_s > 0:
        share = max(a.budget - P0, 0.0) / len(names)
        for n in names:
            credit[n] = max(0.0, min(a.credit_s * share, credit[n] + (share - dyn_s[n]) * dt))
    # --uniform: equal shares in every window, so nobody is ever above its share and all tenants are throttled
    act = decide(a.mode, names, v, {} if a.uniform else frac, contended, credit=credit if a.credit_s > 0 else None,
                 all_if_none=not a.largest_only)
    if a.batch_first and a.mode == "budget":
        act = batch_first(act, names, list(url), vf, a.floor)
    if a.protect and a.mode == "budget":
        act.update({n: RELEASE for n in url})
    ratio = 0.95
    if a.law == "model":  # this window's power split by this window's attribution: EWMA shares would lag A's onset
        split = {n: y * raw[n] / tr if tr > 0 else y / len(names) for n in names}
        ratio = model_ratio(sum(split[n] for n in names if act[n] == THROTTLE),
                            sum(split[n] for n in names if act[n] != THROTTLE), a.budget, P0)
    for n in names:
        if act[n] == THROTTLE:
            vf[n] = max(a.floor, int(vf[n] * ratio))
        elif act[n] == RELEASE:
            vf[n] = min(1000, vf[n] + 30)
        shm[n].vf_milli = 0 if vf[n] >= 1000 else vf[n]
    if log:
        log.write(f"{time.time():.3f},{time.time() - t_start:.2f},{P:.1f},{P0:.1f},{probed},{mhz:.0f},{int(bool(contended))}," +
                  ",".join(f"{dyn_s[n]:.1f},{v.get(n, -1):.2f},{vf[n]},{credit[n]:.0f},{J.get(n, 0.0):.3f}" for n in names) + "\n")
for n in names:
    shm[n].vf_milli = 0
