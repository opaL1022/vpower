#!/usr/bin/env python3
"""vPower interleaving arbiter: two tenants take turns on the GPU instead of running at the same time (shim15).
Work conserving: the holder keeps the GPU until it goes idle or its quantum ends and the other tenant is waiting. The
next tenant starts only after the holder's estimated queue has drained.
Usage: vp_inter.py --tenants A,B --quantum_ms 10 --maxq_us 1500 --secs 100
"""
import argparse, ctypes, mmap, os, signal, sys, time


class VpKernel(ctypes.Structure):
    _fields_ = [("name", ctypes.c_char * 96), ("count", ctypes.c_uint64)]


class GtEnt(ctypes.Structure):
    _fields_ = [("key", ctypes.c_uint64), ("ms", ctypes.c_float), ("pad", ctypes.c_float), ("t", ctypes.c_double)]


class VpShm(ctypes.Structure):  # src/vp_shm15.h
    _fields_ = [("magic", ctypes.c_uint32), ("pid", ctypes.c_int32), ("launches", ctypes.c_uint64),
                ("nk", ctypes.c_uint32), ("k", VpKernel * 64), ("eff_mhz_last", ctypes.c_double),
                ("eff_mhz_sum", ctypes.c_double), ("probe_count", ctypes.c_uint64), ("bw_gbs_last", ctypes.c_double),
                ("bw_gbs_sum", ctypes.c_double), ("bw_count", ctypes.c_uint64), ("pace_us", ctypes.c_uint32),
                ("pause", ctypes.c_uint32), ("pace_cls", ctypes.c_uint32 * 4), ("gt_head", ctypes.c_uint64),
                ("gt", GtEnt * 512), ("duty_pct", ctypes.c_uint32), ("duty_period_us", ctypes.c_uint32),
                ("vf_milli", ctypes.c_uint32), ("vdv_spins", ctypes.c_uint32), ("busy_us", ctypes.c_uint64),
                ("busy_cls_us", ctypes.c_uint64 * 3), ("maxq_us", ctypes.c_uint32), ("waiting", ctypes.c_uint32),
                ("vft_us", ctypes.c_uint64)]


def attach(name):
    p = f"/dev/shm/vp_{name}"
    t0 = time.time()
    while not (os.path.exists(p) and os.path.getsize(p) >= ctypes.sizeof(VpShm)):
        if time.time() - t0 > 120:
            raise SystemExit(f"no shm {p}")
        time.sleep(0.1)
    return VpShm.from_buffer(mmap.mmap(os.open(p, os.O_RDWR), ctypes.sizeof(VpShm)))


ap = argparse.ArgumentParser()
ap.add_argument("--tenants", required=True)
ap.add_argument("--quantum_ms", type=float, default=10)
ap.add_argument("--maxq_us", type=int, default=1500)
ap.add_argument("--secs", type=float, default=100)
a = ap.parse_args()
n1, n2 = a.tenants.split(",")
s = {n1: attach(n1), n2: attach(n2)}
stop = []
signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
now_us = lambda: int(time.monotonic() * 1e6)
for x in s.values():
    x.maxq_us, x.waiting = a.maxq_us, 0
H, O = n1, n2
s[O].pause, s[H].pause = 1, 0
hold0 = now_us()
switches = polls = both = drained_late = 0
t_end = time.time() + a.secs
try:
    while not stop and time.time() < t_end:
        t = now_us()
        idle = s[H].vft_us <= t
        polls += 1
        both += not idle and s[O].vft_us > t
        if s[O].waiting and (idle or t - hold0 > a.quantum_ms * 1000):
            s[H].pause = 1
            t1 = now_us()
            while s[H].vft_us > now_us() and now_us() - t1 < 20000:
                time.sleep(0.0001)
            drained_late += s[H].vft_us > now_us()
            s[O].waiting = 0
            s[O].pause = 0
            H, O = O, H
            hold0 = now_us()
            switches += 1
        time.sleep(0.0002)
finally:
    for x in s.values():
        x.maxq_us, x.pause, x.waiting = 0, 0, 0
    print(f"switches={switches} polls={polls} both_busy={both / max(polls, 1):.4f} drain_timeouts={drained_late}", flush=True)
