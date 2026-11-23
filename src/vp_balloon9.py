#!/usr/bin/env python3
"""vPower balloon v9 = v8 with --floor (lowest vf_milli). vPower balloon v8 = v7 with the GPU-side actuator (shim13 vf_milli, AIMD: over SLO -> vf *= 0.9 min 250, under 0.8 SLO
-> vf += 30), same as vp_power10. (v7:) vPower balloon v7 = v6 with a duty-cycle actuator (shim13 duty_pct over 10 ms windows) instead of per-launch pace, so a
TGS/GPUColo-style controller can throttle an LLM tenant (thousands of kernels per step) fairly: AIMD on duty
(over SLO -> duty *= 0.85, min 5; under 0.8 SLO -> duty += 5). Same actuator as vp_power9.
vPower balloon v6 (= v4 + --min_n; v4 required 20 samples per window, so a TTFT-driven controller never acted).
vPower balloon v3: + --metric itl|ttft (which SGLang histogram drives AIMD) and --mode power (black-box: NVML only;
inflate while the GPU is power-capped or above --power_w, deflate below --power_w - 40 W; no tenant metric used).
(v2: per-class pacing via vp_shm7.h pace_cls, idle deflate) for multi-tenant sharing (hypervisor-side controller).

Protected tenant A exposes its SLO metric (SGLang Prometheus histogram sglang:inter_token_latency_seconds).
Batch tenant B runs under the vPower shim (LD_PRELOAD, VP_TENANT=<name>), which sleeps pace_us before every launch.
Every --period seconds the controller computes A's recent ITL p90 from histogram deltas and adjusts B's pace (AIMD):
  p90 > SLO        -> pace = max(--min_pace, 2 * pace)       (inflate the balloon: B launches less, uses less BW/power)
  p90 < 0.8 * SLO  -> pace = int(0.8 * pace) (0 below 20 us) (deflate)
Writes a CSV log: t, itl_p50_ms, itl_p90_ms, n_tokens, pace_us, B_launches.
Usage: vp_balloon.py --url http://127.0.0.1:PORT/metrics --tenant B --slo_ms 8 --log out.csv [--mode fixed --pace 0]
"""
import argparse, ctypes, mmap, os, time, urllib.request


class VpKernel(ctypes.Structure):
    _fields_ = [("name", ctypes.c_char * 96), ("count", ctypes.c_uint64)]


class GtEnt(ctypes.Structure):
    _fields_ = [("key", ctypes.c_uint64), ("ms", ctypes.c_float), ("pad", ctypes.c_float), ("t", ctypes.c_double)]


class VpShm(ctypes.Structure):  # mirrors src/vp_shm.h
    _fields_ = [("magic", ctypes.c_uint32), ("pid", ctypes.c_int32), ("launches", ctypes.c_uint64),
                ("nk", ctypes.c_uint32), ("k", VpKernel * 64), ("eff_mhz_last", ctypes.c_double),
                ("eff_mhz_sum", ctypes.c_double), ("probe_count", ctypes.c_uint64), ("bw_gbs_last", ctypes.c_double),
                ("bw_gbs_sum", ctypes.c_double), ("bw_count", ctypes.c_uint64), ("pace_us", ctypes.c_uint32),
                ("pause", ctypes.c_uint32), ("pace_cls", ctypes.c_uint32 * 4), ("gt_head", ctypes.c_uint64),
                ("gt", GtEnt * 512), ("duty_pct", ctypes.c_uint32), ("duty_period_us", ctypes.c_uint32),
                ("vf_milli", ctypes.c_uint32), ("vdv_spins", ctypes.c_uint32)]  # vp_shm13.h prefix


HIST = "sglang:inter_token_latency_seconds_bucket"


def read_hist(url):
    b = {}
    with urllib.request.urlopen(url, timeout=2) as r:
        for line in r.read().decode().splitlines():
            if line.startswith(HIST):
                le = line.split('le="')[1].split('"')[0]
                b[float("inf") if le == "+Inf" else float(le)] = float(line.rsplit(" ", 1)[1])
    return b


def quant(delta, q):
    tot = delta.get(float("inf"), 0.0)
    if tot <= 0:
        return 0.0, 0
    for le in sorted(delta):
        if delta[le] >= q * tot:
            return le, int(tot)
    return float("inf"), int(tot)


ap = argparse.ArgumentParser()
ap.add_argument("--url", required=True)
ap.add_argument("--tenant", default="B")
ap.add_argument("--slo_ms", type=float, default=8.0)
ap.add_argument("--period", type=float, default=0.25)
ap.add_argument("--min_pace", type=int, default=100)
ap.add_argument("--max_pace", type=int, default=50000)
ap.add_argument("--mode", default="aimd", choices=["aimd", "fixed", "power"])
ap.add_argument("--pace", type=int, default=0)
ap.add_argument("--log", default="")
ap.add_argument("--secs", type=float, default=600)
ap.add_argument("--metric", default="itl", choices=["itl", "ttft"])
ap.add_argument("--floor", type=int, default=250)
ap.add_argument("--min_n", type=int, default=20, help="samples needed in a window before acting (TTFT: ~req/s * period)")
ap.add_argument("--power_w", type=float, default=620.0)
ap.add_argument("--cls", type=int, default=0, help="0 = pace every launch (pace_us); 1/2 = pace only that kernel class")
ap.add_argument("--idle_deflate", type=int, default=1, help="deflate when A produced too few tokens in the window")
a = ap.parse_args()

if a.metric == "ttft":
    HIST = "sglang:time_to_first_token_seconds_bucket"
nv = None
if a.mode == "power":
    import pynvml
    pynvml.nvmlInit()
    nv = pynvml.nvmlDeviceGetHandleByIndex(0)
path = f"/dev/shm/vp_{a.tenant}"
t0 = time.time()
while not os.path.exists(path) and time.time() - t0 < 60:
    time.sleep(0.1)
fd = os.open(path, os.O_RDWR)
mm = mmap.mmap(fd, ctypes.sizeof(VpShm))
shm = VpShm.from_buffer(mm)
pace = 1000   # vf_milli, start unrestricted
shm.duty_period_us = 10000


def put(p):  # p = vf_milli (1000 = unrestricted)
    shm.vf_milli = 0 if p >= 1000 else max(a.floor, int(p))


put(pace)
log = open(a.log, "w", buffering=1) if a.log else None
if log:
    log.write("t,itl_p50_ms,itl_p90_ms,n_tok,duty_pct,b_launches\n")
prev = None
t0 = time.time()
while time.time() - t0 < a.secs:
    time.sleep(a.period)
    try:
        cur = read_hist(a.url)
    except Exception:
        continue
    if nv is not None:
        pw = pynvml.nvmlDeviceGetPowerUsage(nv) / 1000.0
        capped = bool(pynvml.nvmlDeviceGetCurrentClocksEventReasons(nv) & (0x4 | 0x8 | 0x20 | 0x40))  # power cap, hw slowdown, sw/hw thermal
        if capped or pw > a.power_w:
            pace = min(a.max_pace, max(a.min_pace, 2 * pace))
        elif pw < a.power_w - 40:
            pace = int(0.8 * pace)
            if pace < 20:
                pace = 0
        put(pace)
    if prev is not None:
        d = {k: cur[k] - prev.get(k, 0.0) for k in cur}
        p50, n = quant(d, 0.5)
        p90, _ = quant(d, 0.9)
        if a.mode == "aimd" and n >= a.min_n:
            if p90 * 1e3 > a.slo_ms:
                pace = max(a.floor, int(pace * 0.9))
            elif p90 * 1e3 < 0.8 * a.slo_ms:
                pace = min(1000, pace + 30)
            put(pace)
        elif a.mode == "aimd" and a.idle_deflate:
            pace = min(1000, pace + 30)
            put(pace)
        if log:
            log.write(f"{time.time() - t0:.2f},{p50 * 1e3:.2f},{p90 * 1e3:.2f},{n},{pace},{shm.launches}\n")
    prev = cur
put(1000)
