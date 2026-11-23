#!/usr/bin/env python3
"""vPower raw trace recorder: cumulative energy, clock, throttle reasons and every tenant's busy/launch counters, so that
attribution estimators can be replayed offline. Read-only on the tenants unless --dither is given.
Usage: vp_trace.py --tenant A --tenant G --secs 28 --out x.csv [--dither G:400:4]
--dither NAME:VF:S writes vf_milli of NAME as a square wave (S seconds at VF, S seconds free).
"""
import argparse, ctypes, mmap, os, signal, time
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


def attach(name):
    p = f"/dev/shm/vp_{name}"
    t0 = time.time()
    while not (os.path.exists(p) and os.path.getsize(p) >= ctypes.sizeof(VpShm)):
        if time.time() - t0 > 60:
            raise SystemExit(f"no shm {p}")
        time.sleep(0.1)
    return VpShm.from_buffer(mmap.mmap(os.open(p, os.O_RDWR), ctypes.sizeof(VpShm)))


ap = argparse.ArgumentParser()
ap.add_argument("--tenant", action="append", default=[])  # log name=shm name, or just the shm name
ap.add_argument("--secs", type=float, default=30)
ap.add_argument("--period", type=float, default=0.25)
ap.add_argument("--out", required=True)
ap.add_argument("--dither", default="")
ap.add_argument("--fixed_vf", default="", help="NAME:VF, constant vf_milli for the whole arm")
a = ap.parse_args()

shm = {}
for s in a.tenant:
    n, _, real = s.partition("=")
    shm[n] = attach(real or n)
pynvml.nvmlInit()
h = pynvml.nvmlDeviceGetHandleByIndex(0)
stop = []
signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
dn, dvf, ds = None, 1000, 1.0
if a.dither:
    dn, x, y = a.dither.split(":")
    dvf, ds = int(x), float(y)
if a.fixed_vf:
    fn, x = a.fixed_vf.split(":")
    shm[fn].vf_milli = int(x)
names = list(shm)
cols = ["t", "mJ", "mhz", "reasons"]
for n in names:
    cols += [f"launch_{n}", f"b0_{n}", f"b1_{n}", f"b2_{n}", f"vf_{n}", f"spins_{n}"]
f = open(a.out, "w", buffering=1)
f.write(",".join(cols) + "\n")
t0 = time.time()
while not stop and time.time() - t0 < a.secs:
    t1, mh = time.time(), []
    while time.time() - t1 < a.period:
        mh.append(pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_SM))
        time.sleep(0.02)
    t = time.time() - t0
    if dn:
        shm[dn].vf_milli = dvf if int(t / ds) % 2 == 0 else 0
    row = [f"{t:.3f}", str(pynvml.nvmlDeviceGetTotalEnergyConsumption(h)), f"{sum(mh) / len(mh):.0f}",
           str(pynvml.nvmlDeviceGetCurrentClocksEventReasons(h))]
    for n in names:
        s = shm[n]
        row += [str(s.launches), *[str(s.busy_cls_us[k]) for k in range(3)], str(s.vf_milli), str(s.vdv_spins)]
    f.write(",".join(row) + "\n")
if dn:
    shm[dn].vf_milli = 0
if a.fixed_vf:
    shm[fn].vf_milli = 0
