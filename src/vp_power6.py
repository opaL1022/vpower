#!/usr/bin/env python3
"""vPower power-isolation controller (v6): three semantics for sharing ONE GPU power budget among tenants.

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


class VpShm(ctypes.Structure):  # prefix of src/vp_shm8.h (only the gate fields are used here)
    _fields_ = [("magic", ctypes.c_uint32), ("pid", ctypes.c_int32), ("launches", ctypes.c_uint64),
                ("nk", ctypes.c_uint32), ("k", VpKernel * 64), ("eff_mhz_last", ctypes.c_double),
                ("eff_mhz_sum", ctypes.c_double), ("probe_count", ctypes.c_uint64), ("bw_gbs_last", ctypes.c_double),
                ("bw_gbs_sum", ctypes.c_double), ("bw_count", ctypes.c_uint64), ("pace_us", ctypes.c_uint32),
                ("pause", ctypes.c_uint32)]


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


pace = {n: 0 for n in names}
dyn_est = {n: 0.0 for n in names}
for n in names:
    shm[n].pace_us = 0
    shm[n].pause = 0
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
    log.write("t,phase,P,P0," + ",".join(f"dyn_{n}" for n in names) + "," + ",".join(f"pace_{n}" for n in names) + ",reasons\n")
    log.write(f"0,init,0,{P0:.1f}," + ",".join(f"{share[n]:.0f}" for n in names) + "," + ",".join("0" for _ in names) + ",0\n")

t_start = time.time()
next_probe = time.time() + 1.0
rr = 0
while time.time() - t_start < a.secs:
    if a.policy != "none" and time.time() >= next_probe:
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
    P = power_over(a.period)
    rs = pynvml.nvmlDeviceGetCurrentClocksEventReasons(h)
    contended = P > a.target_w or bool(rs & EV)
    tot_est = sum(dyn_est.values())
    dyn = {n: (max(P - P0, 0.0) * dyn_est[n] / tot_est if tot_est > 0 else 0.0) for n in names}
    for n in names:
        if a.policy == "none":
            want = 0
        elif a.policy == "priority":
            want = 1 if (n == a.low and contended) else -1
        elif a.policy == "static":
            want = 1 if dyn[n] > share[n] else -1
        else:  # shares
            want = 1 if (contended and dyn[n] > share[n]) else -1
        if want > 0:
            pace[n] = min(a.max_pace, max(a.min_pace, 2 * pace[n]))
        elif want < 0:
            pace[n] = int(0.8 * pace[n])
            if pace[n] < 20:
                pace[n] = 0
        shm[n].pace_us = pace[n]
    if log:
        log.write(f"{time.time() - t_start:.2f},ctl,{P:.1f},{P0:.1f}," + ",".join(f"{dyn[n]:.1f}" for n in names) + "," +
                  ",".join(str(pace[n]) for n in names) + f",{rs}\n")
for n in names:
    shm[n].pace_us = 0
    shm[n].pause = 0
