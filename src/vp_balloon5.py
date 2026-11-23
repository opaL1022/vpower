#!/usr/bin/env python3
"""vPower balloon v5: fully black-box, runtime-only control (no application metric, no offline profiling).

Victim signal: the protected tenant A runs under shim8 with VP_GTIME=1, which writes the GPU time of every
cuGraphLaunch (keyed by graph-exec handle) into /dev/shm/vp_<A>. Baseline: every --probe_s seconds the controller
pauses the batch tenant B for --probe_ms (shim gate `pause`) and records, per graph key, the median GPU time A's
graphs take while B is quiet (EWMA over probes). Between probes it computes the median of (time / baseline[key]) over
the last --period seconds = A's slowdown caused by co-location, and runs AIMD on B's pace:
  slowdown > 1 + thr      -> pace = max(min_pace, 2 * pace)
  slowdown < 1 + thr / 2  -> pace = int(0.8 * pace)
Optional --power: additionally inflate while NVML reports a power-cap / thermal clock event (black-box too).
Log CSV: t, phase, slowdown, n, pace_us, keys_with_baseline.
"""
import argparse, ctypes, mmap, os, statistics, time

GT = 512


class VpKernel(ctypes.Structure):
    _fields_ = [("name", ctypes.c_char * 96), ("count", ctypes.c_uint64)]


class GtEnt(ctypes.Structure):
    _fields_ = [("key", ctypes.c_uint64), ("ms", ctypes.c_float), ("pad", ctypes.c_float), ("t", ctypes.c_double)]


class VpShm(ctypes.Structure):  # mirrors src/vp_shm8.h (sizeof 19048)
    _fields_ = [("magic", ctypes.c_uint32), ("pid", ctypes.c_int32), ("launches", ctypes.c_uint64),
                ("nk", ctypes.c_uint32), ("k", VpKernel * 64), ("eff_mhz_last", ctypes.c_double),
                ("eff_mhz_sum", ctypes.c_double), ("probe_count", ctypes.c_uint64), ("bw_gbs_last", ctypes.c_double),
                ("bw_gbs_sum", ctypes.c_double), ("bw_count", ctypes.c_uint64), ("pace_us", ctypes.c_uint32),
                ("pause", ctypes.c_uint32), ("pace_cls", ctypes.c_uint32 * 4), ("gt_head", ctypes.c_uint64),
                ("gt", GtEnt * GT)]


def attach(name, timeout=120):
    path = f"/dev/shm/vp_{name}"
    t0 = time.time()
    while not (os.path.exists(path) and os.path.getsize(path) >= ctypes.sizeof(VpShm)):
        if time.time() - t0 > timeout:
            raise SystemExit(f"no shm {path}")
        time.sleep(0.1)
    fd = os.open(path, os.O_RDWR)
    return VpShm.from_buffer(mmap.mmap(fd, ctypes.sizeof(VpShm)))


ap = argparse.ArgumentParser()
ap.add_argument("--victim", default="A")
ap.add_argument("--batch", default="B")
ap.add_argument("--thr", type=float, default=0.15)
ap.add_argument("--period", type=float, default=0.25)
ap.add_argument("--probe_s", type=float, default=5.0)
ap.add_argument("--probe_ms", type=float, default=300.0)
ap.add_argument("--min_pace", type=int, default=100)
ap.add_argument("--max_pace", type=int, default=50000)
ap.add_argument("--mode", default="aimd", choices=["aimd", "fixed"])
ap.add_argument("--power", action="store_true")
ap.add_argument("--log", default="")
ap.add_argument("--secs", type=float, default=600)
a = ap.parse_args()

A = attach(a.victim)
B = attach(a.batch)
nv = None
if a.power:
    import pynvml
    pynvml.nvmlInit()
    nv = pynvml.nvmlDeviceGetHandleByIndex(0)
log = open(a.log, "w", buffering=1) if a.log else None
if log:
    log.write("t,phase,slowdown,n,pace_us,keys\n")

head = A.gt_head
base = {}          # key -> baseline ms (EWMA of probe medians)
pace = 0
B.pace_us = 0
t0 = time.time()
next_probe = time.time() + 1.0


def take():
    """New ring entries since the last call: list of (key, ms, t)."""
    global head
    h = A.gt_head
    if h - head > GT:
        head = h - GT
    out = []
    for i in range(head, h):
        e = A.gt[i % GT]
        out.append((e.key, e.ms, e.t))
    head = h
    return out


while time.time() - t0 < a.secs:
    now = time.time()
    if a.mode == "aimd" and now >= next_probe:
        # probe: pause B, let in-flight B work drain, measure A alone
        B.pause = 1
        time.sleep(0.05)
        take()
        time.sleep(a.probe_ms / 1000.0)
        per = {}
        for k, ms, _ in take():
            per.setdefault(k, []).append(ms)
        B.pause = 0
        for k, v in per.items():
            m = statistics.median(v)
            base[k] = m if k not in base else 0.7 * base[k] + 0.3 * m
        next_probe = time.time() + a.probe_s
        if log:
            log.write(f"{time.time() - t0:.2f},probe,1.0,{sum(len(v) for v in per.values())},{pace},{len(base)}\n")
        continue
    time.sleep(a.period)
    ents = take()
    rs = [ms / base[k] for k, ms, _ in ents if k in base and base[k] > 0]
    sd = statistics.median(rs) if rs else 0.0
    if a.mode == "aimd":
        hot = False
        if nv is not None:
            hot = bool(pynvml.nvmlDeviceGetCurrentClocksEventReasons(nv) & (0x4 | 0x8 | 0x20 | 0x40))
        if (len(rs) >= 5 and sd > 1 + a.thr) or hot:
            pace = min(a.max_pace, max(a.min_pace, 2 * pace))
        elif not rs or sd < 1 + a.thr / 2:
            pace = int(0.8 * pace)
            if pace < 20:
                pace = 0
        B.pace_us = pace
    if log:
        log.write(f"{time.time() - t0:.2f},ctl,{sd:.3f},{len(rs)},{pace},{len(base)}\n")
B.pace_us = 0
B.pause = 0
