#!/usr/bin/env python3
"""vPower power-isolation controller (v13) = v12 with --floor applied to every policy (priority too), for a fair
unidirectional comparison with a TGS-style controller at the same floor.
vPower power-isolation controller (v12): shares become proportional and gentle.
 - contention = actual clock loss: mean SM clock over the period below (1 - --loss) x f_max (default 3 %), instead of any
   power/thermal event (bursty prefill trips the instantaneous cap at ~450 W average while the clock barely moves: S23);
 - shares policy: under contention, a tenant whose fraction of the current dynamic power exceeds its weight (equal by
   default) + 0.05 is throttled (vf *= 0.95 per period, floor --floor), everyone else is released (+30); without
   contention everyone is released -- so it only removes as much as needed to stop the clock loss, and never acts on
   symmetric tenants (each holds 1/n). No absolute watt share (v11's (target - P0)/n was smaller than one LLM's need
   because two idle servers already hold ~300 W).
(v11 docstring follows)
vPower power-isolation controller (v11): attribution by KERNEL CLASS. Each tenant's shim14 publishes busy time per
kernel class (0 other, 1 bandwidth, 2 compute/tensor); the controller learns one watts-per-busy-second coefficient per
class (RLS on the class busy fractions summed over tenants: P - P0 ~ sum_c w_c X_c) and charges each tenant
sum_c w_c x_{tenant,c}. Classes interleave inside every tenant, so the w_c are identifiable even when the tenants are
identical and always concurrent; identical tenants then get identical power (v9/v10 regressed on tenants, which is
unidentifiable in that case: S21b/S22). Actuator as v10 (GPU-side idle insertion via vf_milli).
(v10 docstring follows)
vPower power-isolation controller (v10): actuator = GPU-side idle insertion (shim13 vf_milli with
VP_SENS_DEFAULT=1, i.e. every kernel is followed by an on-stream spin of est * (1/vf - 1)) instead of the launch-side duty
cycle, which cannot cut the power of an LLM tenant (the scheduler enqueues a whole prefill ahead; S21). RLS attribution is
regularised (initial covariance 50, forgetting 0.995): with similar, always-concurrent tenants the data only identify the
sum of the coefficients, which then move together, so power is split by busy time (S21: unregularised RLS split two
identical tenants 78 W / 280 W). AIMD on vf: over -> vf *= 0.9 (min 250), under 0.9 share -> vf += 30 (max 1000).
(v9 docstring follows)
vPower power-isolation controller (v9): duty-cycle actuator (as v7) + activity-based attribution that stays valid
under the power cap. Each tenant's shim13 publishes busy_us (cumulative estimated GPU busy time); per period the
controller regresses the dynamic power P - P0 on the tenants' busy fractions x_i with recursive least squares
(forgetting 0.98, coefficients >= 0, start 300 W per unit busy): P - P0 ~ sum c_i x_i. dyn_i = c_i x_i, rescaled to
sum to P - P0. No pause probes after the initial P0 measurement (pausing a tenant under the cap is biased: S18b/S18c).
(v7 docstring follows)
vPower power-isolation controller (v7): v6 with a duty-cycle actuator (shim10 duty_pct over 10 ms windows) instead
of per-launch sleeps (a per-launch sleep multiplies by the number of launches: a 1,000-kernel LLM prefill paced at
1.6 ms became 17 s in S18), dynamic power smoothed over ~1 s (EWMA 0.3 per 0.25 s window), and gentle AIMD on duty:
over share -> duty *= 0.85 (min 5 %), under 0.9 * share -> duty += 5 (max 100 = unrestricted).
(v6 docstring follows)
vPower power-isolation controller (v6): three semantics for sharing ONE GPU power budget among tenants.

The GPU has one chip-wide clock and one power cap; partitions have no power cap of their own. Each tenant runs under
the vPower shim (shim9: kernel AND graph launches honour `pause` / `pace_us` in /dev/shm/vp_<tenant>), so the
controller can only shape a tenant's power by pacing its launches. Everything is measured at runtime, black-box:

  attribution  every --probe_s seconds one tenant (round robin) is paused for --probe_ms; the drop of the NVML energy-
               derived power during the pause is that tenant's dynamic power (EWMA). The power with every tenant
               paused is P0 (idle + clocks up). Per period, the current dynamic power P - P0 is split in proportion
               to the probe estimates.
  policies     priority : if P > target or a power/thermal clock event is active -> inflate the --low tenant's pace
                          (only that tenant is ever paced; it is the S16c balloon)
               static   : each tenant X has share s_X watts of dynamic power; dyn_X > s_X -> inflate X, else deflate X
                          ("each tenant gets its own smaller GPU")
               shares   : like static, but only while the GPU is contended (P > target or clock event); otherwise
                          everyone deflates (work-conserving: unused budget can be borrowed)
               none     : log only
AIMD per tenant: inflate pace = max(min_pace, 2 * pace); deflate pace = 0.8 * pace (0 below 20 us).
Log CSV: t, phase, P, P0, dyn_<t>..., pace_<t>..., reasons
"""
import argparse, ctypes, mmap, os, time

import pynvml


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


def attach(name, timeout=180):
    path = f"/dev/shm/vp_{name}"
    t0 = time.time()
    while not (os.path.exists(path) and os.path.getsize(path) >= ctypes.sizeof(VpShm)):
        if time.time() - t0 > timeout:
            raise SystemExit(f"no shm {path}")
        time.sleep(0.1)
    fd = os.open(path, os.O_RDWR)
    return VpShm.from_buffer(mmap.mmap(fd, os.path.getsize(path)))


ap = argparse.ArgumentParser()
ap.add_argument("--tenants", default="A,B")
ap.add_argument("--policy", default="none", choices=["none", "priority", "static", "shares"])
ap.add_argument("--low", default="B", help="priority policy: the tenant that may be paced")
ap.add_argument("--shares", default="", help="watts of dynamic power per tenant, e.g. A=260,B=260 (default: equal)")
ap.add_argument("--target_w", type=float, default=650.0, help="total power the controller keeps the GPU under")
ap.add_argument("--period", type=float, default=0.25)
ap.add_argument("--probe_s", type=float, default=3.0)
ap.add_argument("--probe_ms", type=float, default=120.0)
ap.add_argument("--min_pace", type=int, default=100)
ap.add_argument("--max_pace", type=int, default=50000)
ap.add_argument("--loss", type=float, default=0.03, help="clock loss that counts as contention")
ap.add_argument("--floor", type=int, default=500, help="lowest vf_milli the shares policy may impose")
ap.add_argument("--log", default="")
ap.add_argument("--secs", type=float, default=600)
a = ap.parse_args()

names = [x for x in a.tenants.split(",") if x]
shm = {n: attach(n) for n in names}
pynvml.nvmlInit()
h = pynvml.nvmlDeviceGetHandleByIndex(0)
EV = 0x4 | 0x8 | 0x20 | 0x40  # power cap, hw slowdown, sw thermal, hw thermal


def energy_mj():
    return pynvml.nvmlDeviceGetTotalEnergyConsumption(h)


def power_over(sec):
    e0, t0 = energy_mj(), time.time()
    time.sleep(sec)
    e1, t1 = energy_mj(), time.time()
    return (e1 - e0) / 1000.0 / max(t1 - t0, 1e-3)


pace = {n: 1000 for n in names}   # vf_milli, 1000 = unrestricted
dyn_s = {n: 0.0 for n in names}
dyn_est = {n: 0.0 for n in names}
for n in names:
    shm[n].pace_us = 0
    shm[n].pause = 0
    shm[n].duty_pct = 0
    shm[n].vf_milli = 0
    shm[n].duty_period_us = 10000
    shm[n].duty_pct = 0
# P0: everyone paused
for n in names:
    shm[n].pause = 1
time.sleep(0.08)
P0 = power_over(0.25)
for n in names:
    shm[n].pause = 0
D = max(a.target_w - P0, 50.0)
share = {n: D / len(names) for n in names}
for kv in [x for x in a.shares.split(",") if x]:
    k, v = kv.split("=")
    share[k] = float(v)

log = open(a.log, "w", buffering=1) if a.log else None
if log:
    log.write("t,phase,P,P0," + ",".join(f"dyn_{n}" for n in names) + "," + ",".join(f"vf_{n}" for n in names) + ",reasons\n")
    log.write(f"0,init,0,{P0:.1f}," + ",".join(f"{share[n]:.0f}" for n in names) + "," + ",".join("0" for _ in names) + ",0\n")

lam = 0.99
fmax = pynvml.nvmlDeviceGetMaxClockInfo(h, pynvml.NVML_CLOCK_SM)
c = [300.0, 300.0, 300.0]   # W per busy-second for classes other / bandwidth / compute
Pm = [[1e3 if i == j else 0.0 for j in range(3)] for i in range(3)]
prev_c = {n: [shm[n].busy_cls_us[k] for k in range(3)] for n in names}
t_start = time.time()
next_probe = time.time() + 1.0
rr = 0
while time.time() - t_start < a.secs:
    if False:  # v9: no pause probes
        n = names[rr % len(names)]
        rr += 1
        P_before = power_over(0.1)
        shm[n].pause = 1
        time.sleep(0.03)
        P_paused = power_over(a.probe_ms / 1000.0)
        shm[n].pause = 0
        d = max(P_before - P_paused, 0.0)
        dyn_est[n] = d if dyn_est[n] == 0 else 0.7 * dyn_est[n] + 0.3 * d
        next_probe = time.time() + a.probe_s
        if log:
            log.write(f"{time.time() - t_start:.2f},probe_{n},{P_before:.1f},{P_paused:.1f}," +
                      ",".join(f"{dyn_est[m]:.1f}" for m in names) + "," + ",".join(str(pace[m]) for m in names) + ",0\n")
        continue
    e0_, t0_ = energy_mj(), time.time()
    mh = []
    while time.time() - t0_ < a.period:
        mh.append(pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_SM))
        time.sleep(0.02)
    P = (energy_mj() - e0_) / 1000.0 / max(time.time() - t0_, 1e-3)
    mhz_avg = sum(mh) / len(mh)
    rs = pynvml.nvmlDeviceGetCurrentClocksEventReasons(h)
    contended = mhz_avg < (1.0 - a.loss) * fmax
    # class-based attribution (RLS over kernel classes, coefficients shared by all tenants)
    dt = a.period
    xt = {}
    for n in names:
        cur = [shm[n].busy_cls_us[k] for k in range(3)]
        xt[n] = [max(0.0, (cur[k] - prev_c[n][k]) / 1e6 / dt) for k in range(3)]
        prev_c[n] = cur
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
    tr = sum(raw.values())
    dyn = {n: (y * raw[n] / tr if tr > 0 else y / len(names)) for n in names}
    tot_est = 1.0
    for n in names:
        dyn_s[n] = dyn[n] if dyn_s[n] == 0 else 0.7 * dyn_s[n] + 0.3 * dyn[n]
        if a.policy == "none":
            want = 0
        elif a.policy == "priority":
            want = 1 if (n == a.low and contended) else -1
        elif a.policy == "static":
            want = 1 if dyn_s[n] > share[n] else (-1 if dyn_s[n] < 0.9 * share[n] else 0)
        else:  # shares (proportional, under contention only)
            tot_dyn = sum(dyn_s.values())
            frac = dyn_s[n] / tot_dyn if tot_dyn > 0 else 0.0
            want = 1 if (contended and frac > 1.0 / len(names) + 0.05) else -1
        if want > 0:
            pace[n] = max(a.floor, int(pace[n] * (0.95 if a.policy == "shares" else 0.9)))
        elif want < 0:
            pace[n] = min(1000, pace[n] + 30)
        shm[n].vf_milli = 0 if pace[n] >= 1000 else pace[n]
    if log:
        log.write(f"{time.time() - t_start:.2f},ctl,{P:.1f},{P0:.1f}," + ",".join(f"{dyn[n]:.1f}" for n in names) + "," +
                  ",".join(str(pace[n]) for n in names) + f",{rs}:{mhz_avg:.0f}\n")
for n in names:
    shm[n].pace_us = 0
    shm[n].pause = 0
    shm[n].duty_pct = 0
    shm[n].vf_milli = 0
