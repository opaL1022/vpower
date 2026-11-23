#!/usr/bin/env python3
"""(v3: --floor) Bidirectional TGS-style controller (baseline for vPower). Every tenant has a latency SLO (SGLang TTFT histogram,
p90 over --period). v_i = p90_i / SLO_i. If the worst tenant violates (v > 1) and is worse than the other by > --margin,
the OTHER tenant is throttled (vf *= 0.9, min 250) and the worst one released (vf += 30); if every tenant is within
0.8 x SLO, all are released. Same GPU-side actuator (shim13/14 vf_milli) as vp_power10/11. Needs each tenant's
application metric and SLO (that is the point of the comparison: performance feedback vs power attribution).
Usage: vp_tgs2.py --tenant A=http://...:P1/metrics:SLO_ms --tenant B=http://...:P2/metrics:SLO_ms --log out.csv
"""
import argparse, ctypes, mmap, os, time, urllib.request


class VpKernel(ctypes.Structure):
    _fields_ = [("name", ctypes.c_char * 96), ("count", ctypes.c_uint64)]


class GtEnt(ctypes.Structure):
    _fields_ = [("key", ctypes.c_uint64), ("ms", ctypes.c_float), ("pad", ctypes.c_float), ("t", ctypes.c_double)]


class VpShm(ctypes.Structure):  # prefix of src/vp_shm14.h
    _fields_ = [("magic", ctypes.c_uint32), ("pid", ctypes.c_int32), ("launches", ctypes.c_uint64),
                ("nk", ctypes.c_uint32), ("k", VpKernel * 64), ("eff_mhz_last", ctypes.c_double),
                ("eff_mhz_sum", ctypes.c_double), ("probe_count", ctypes.c_uint64), ("bw_gbs_last", ctypes.c_double),
                ("bw_gbs_sum", ctypes.c_double), ("bw_count", ctypes.c_uint64), ("pace_us", ctypes.c_uint32),
                ("pause", ctypes.c_uint32), ("pace_cls", ctypes.c_uint32 * 4), ("gt_head", ctypes.c_uint64),
                ("gt", GtEnt * 512), ("duty_pct", ctypes.c_uint32), ("duty_period_us", ctypes.c_uint32),
                ("vf_milli", ctypes.c_uint32), ("vdv_spins", ctypes.c_uint32)]


def attach(name):
    p = f"/dev/shm/vp_{name}"
    t0 = time.time()
    while not (os.path.exists(p) and os.path.getsize(p) >= ctypes.sizeof(VpShm)):
        if time.time() - t0 > 120:
            raise SystemExit(f"no shm {p}")
        time.sleep(0.1)
    return VpShm.from_buffer(mmap.mmap(os.open(p, os.O_RDWR), ctypes.sizeof(VpShm)))


def hist(url):
    b = {}
    with urllib.request.urlopen(url, timeout=2) as r:
        for line in r.read().decode().splitlines():
            if line.startswith("sglang:time_to_first_token_seconds_bucket"):
                le = line.split('le="')[1].split('"')[0]
                b[float("inf") if le == "+Inf" else float(le)] = b.get(float("inf") if le == "+Inf" else float(le), 0.0) + float(line.rsplit(" ", 1)[1])
    return b


def q(d, p):
    tot = d.get(float("inf"), 0.0)
    if tot <= 0:
        return None, 0
    for le in sorted(d):
        if d[le] >= p * tot:
            return le, int(tot)
    return float("inf"), int(tot)


ap = argparse.ArgumentParser()
ap.add_argument("--tenant", action="append", required=True)
ap.add_argument("--period", type=float, default=1.0)
ap.add_argument("--min_n", type=int, default=3)
ap.add_argument("--margin", type=float, default=0.1)
ap.add_argument("--floor", type=int, default=250)
ap.add_argument("--log", default="")
ap.add_argument("--secs", type=float, default=600)
a = ap.parse_args()
ten = []
for spec in a.tenant:
    name, rest = spec.split("=", 1)
    url, slo = rest.rsplit(":", 1)
    ten.append((name, url, float(slo) / 1000.0))
shm = {n: attach(n) for n, _, _ in ten}
vf = {n: 1000 for n, _, _ in ten}
for n in vf:
    shm[n].vf_milli = 0
prev = {n: None for n, _, _ in ten}
log = open(a.log, "w", buffering=1) if a.log else None
if log:
    log.write("t," + ",".join(f"v_{n},vf_{n}" for n, _, _ in ten) + "\n")
t0 = time.time()
while time.time() - t0 < a.secs:
    time.sleep(a.period)
    v = {}
    for n, url, slo in ten:
        try:
            cur = hist(url)
        except Exception:
            continue
        if prev[n] is not None:
            d = {k: cur[k] - prev[n].get(k, 0.0) for k in cur}
            p90, cnt = q(d, 0.9)
            if p90 is not None and cnt >= a.min_n:
                v[n] = p90 / slo
        prev[n] = cur
    if len(v) == len(ten):
        worst = max(v, key=v.get)
        others = [n for n in v if n != worst]
        if v[worst] > 1 and all(v[worst] - v[o] > a.margin for o in others):
            for o in others:
                vf[o] = max(a.floor, int(vf[o] * 0.9))
            vf[worst] = min(1000, vf[worst] + 30)
        elif max(v.values()) < 0.8:
            for n in vf:
                vf[n] = min(1000, vf[n] + 30)
    for n in vf:
        shm[n].vf_milli = 0 if vf[n] >= 1000 else vf[n]
    if log:
        log.write(f"{time.time() - t0:.1f}," + ",".join(f"{v.get(n, -1):.2f},{vf[n]}" for n, _, _ in ten) + "\n")
for n in vf:
    shm[n].vf_milli = 0
