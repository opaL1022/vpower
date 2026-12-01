"""yld_l2.py -- direction 2: does a per-phase L2 policy remove the part of the prefill stretch that is left after the
SMs are separated? Decode partition 40 SM / prefill partition 92 SM (green contexts, vp_gc.so); everything eager.
prefill kernels (on the prefill partition, back-to-back, events around each call):
  reuse : positive control, a 24 MB buffer read `passes` times with ld.global.cg (L2-resident working set)
  fa3p  : stock FA3 prefill, context 4096 + chunk 2048, sm_margin 40 (K/V re-read by every q tile)
  gemm  : bf16 [2048x2048] x [2048x6144] (torch.matmul, cuBLAS)
decode-side load (on the decode partition, launches kept queued for the whole arm):
  none | sdef (plain ld.global stream) | scs (ld.global.cs = evict-first) | sef (L1::no_allocate + L2 evict_first policy)
  | fa3d (stock FA3 decode bs128 ctx2048, sm_margin 92: real decode attention traffic, no hint possible)
  streamers read a 2 GB buffer; blocks per launch chosen at start so the plain streamer runs at ~TARGET GB/s on 40 SM.
prefill-side policy: base | win (access policy window on the prefill stream over the prefill working set, hitRatio 1,
  persisting; persisting L2 set-aside = max) | evl (reuse only: L2 evict_last policy in the kernel)
Every arm: SECS seconds, nvidia-smi SM clock / power every 100 ms. Reported: prefill per-call median (us), decode-load
bandwidth (GB/s), SM MHz median; stretch = t(arm) / t(prefill alone, same policy); clock-normalised stretch =
stretch x MHz(arm) / MHz(alone). REPS interleaved rounds.
usage: python yld_l2.py --out DIR
"""
import argparse, ctypes, json, os, random, statistics, subprocess, sys, threading, time
import torch
from torch.cuda.streams import ExternalStream
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
dev = torch.device("cuda"); NSM = torch.cuda.get_device_properties(0).multi_processor_count
here = os.path.dirname(os.path.abspath(__file__))
yk = ctypes.CDLL(os.environ.get("YK_LIB", os.path.join(here, "yld_k.so")))
yk.yk_attr.restype = ctypes.c_longlong; yk.yk_get_persist_limit.restype = ctypes.c_longlong
from sgl_kernel.flash_attn import flash_attn_with_kvcache as fa
gclib = ctypes.CDLL(os.environ.get("VP_GC_LIB", "vp_gc.so"))
KD = int(os.environ.get("YL_KDEC", "40")); g = KD // 8
for ng in (15, 16, 17):
    gd = list(range(g)); gp = list(range(g, ng + 1))
    A = (ctypes.c_int * len(gp))(*gp); B = (ctypes.c_int * len(gd))(*gd)
    out = (ctypes.c_ulonglong * 2)(); sms = (ctypes.c_int * 2)()
    if gclib.vp_gc_streams(A, len(gp), B, len(gd), out, sms) == 0: break
S_D = ExternalStream(stream_ptr=out[1], device=dev); S_P = ExternalStream(stream_ptr=out[0], device=dev)
ND, NP = int(sms[1]), int(sms[0]); print(f"green: decode {ND} SM, prefill {NP} SM", flush=True)
L2 = yk.yk_attr(2); MAXP = yk.yk_attr(0); MAXW = yk.yk_attr(1)
print(f"L2 {L2 / 2**20:.1f} MB, max persisting {MAXP / 2**20:.1f} MB, max window {MAXW / 2**20:.1f} MB", flush=True)
def sp(s): return ctypes.c_void_p(s.cuda_stream)
sink = torch.zeros(16, dtype=torch.int32, device=dev)
gen = torch.Generator(device=dev); gen.manual_seed(5)

# ---- prefill working sets
RB = int(os.environ.get("YL_REUSE_MB", "24")) << 20; PASSES = int(os.environ.get("YL_PASSES", "8"))
rbuf = torch.randint(0, 1 << 30, (RB // 4,), dtype=torch.int32, device=dev, generator=gen)
C, N, HQ, HK, D = 4096, 2048, 32, 4, 128
kv = torch.randn(2, C + N + 8, 1, HK, D, device=dev, dtype=torch.bfloat16, generator=gen)   # K and V contiguous
qp = torch.randn(N, HQ, D, device=dev, dtype=torch.bfloat16, generator=gen)
pt = torch.arange(C + N, device=dev, dtype=torch.int32).view(1, -1); slp = torch.tensor([C + N], device=dev, dtype=torch.int32)
cuq = torch.tensor([0, N], device=dev, dtype=torch.int32); po = torch.empty(N, HQ, D, device=dev, dtype=torch.bfloat16)
GA = torch.randn(2048, 2048, device=dev, dtype=torch.bfloat16, generator=gen); GB = torch.randn(2048, 6144, device=dev, dtype=torch.bfloat16, generator=gen)
GC = torch.empty(2048, 6144, device=dev, dtype=torch.bfloat16)
PRE = {
    "reuse": (lambda mode: yk.yk_reuse(sp(S_P), mode, NP * 4, ctypes.c_void_p(rbuf.data_ptr()), ctypes.c_size_t(RB), PASSES, ctypes.c_void_p(sink.data_ptr())),
              rbuf.data_ptr(), RB),
    "fa3p": (lambda mode: fa(q=qp, k_cache=kv[0], v_cache=kv[1], page_table=pt, cache_seqlens=slp, cu_seqlens_q=cuq, max_seqlen_q=N,
                             softmax_scale=D ** -0.5, causal=True, sm_margin=NSM - NP, out=po),
             kv.data_ptr(), kv.numel() * 2),
    "gemm": (lambda mode: torch.matmul(GA, GB, out=GC), GB.data_ptr(), GB.numel() * 2),
}
# ---- decode-side loads
SB = 2 << 30; sbuf = torch.empty(SB, dtype=torch.uint8, device=dev).fill_(3)
dq = torch.randn(128, 1, HQ, D, device=dev, dtype=torch.bfloat16, generator=gen)
dk = torch.randn(128 * 2048 + 8, 1, HK, D, device=dev, dtype=torch.bfloat16, generator=gen); dv = torch.randn_like(dk)
dpt = torch.randperm(128 * 2048, device=dev, generator=gen).to(torch.int32).view(128, 2048); dsl = torch.full((128,), 2048, device=dev, dtype=torch.int32)
DBYTES = {"fa3d": dk.numel() * 2 * 2}
STREAM_BLOCKS = [ND]
def dec_launch(kind):
    if kind == "fa3d":
        fa(q=dq, k_cache=dk, v_cache=dv, page_table=dpt, cache_seqlens=dsl, max_seqlen_q=1, softmax_scale=D ** -0.5, causal=True, sm_margin=NSM - ND)
    else:
        mode = {"sdef": 0, "scs": 1, "sef": 2}[kind]
        yk.yk_stream(sp(S_D), mode, STREAM_BLOCKS[0], ctypes.c_void_p(sbuf.data_ptr()), ctypes.c_size_t(SB), ctypes.c_void_p(sink.data_ptr()))
def dec_bytes(kind): return DBYTES.get(kind, SB)

def timed(fn, stream, n):
    ts = []
    with torch.cuda.stream(stream):
        for _ in range(n):
            e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
            e0.record(stream); fn(); e1.record(stream); ts.append((e0, e1))
    torch.cuda.synchronize()
    return statistics.median(x.elapsed_time(y) * 1e3 for x, y in ts)

# calibrate the streamer: blocks per launch on the decode partition -> GB/s; pick the closest to TARGET
TARGET = float(os.environ.get("YL_TARGET_GBS", "2500"))
cal = {}
for bps in (1, 2, 4, 8):
    STREAM_BLOCKS[0] = ND * bps
    with torch.cuda.stream(S_D): dec_launch("sdef"); torch.cuda.synchronize()
    us = timed(lambda: dec_launch("sdef"), S_D, 5); cal[bps] = SB / us / 1e3
print("streamer calibration (blocks/SM -> GB/s): " + json.dumps({k: round(v) for k, v in cal.items()}), flush=True)
best = min(cal, key=lambda k: abs(cal[k] - TARGET)); STREAM_BLOCKS[0] = ND * best
print(f"streamer uses {best} blocks/SM ({cal[best]:.0f} GB/s alone)", flush=True)

def set_policy(pol, pre):
    if pol == "win":
        _, ptr, nb = PRE[pre]
        rc1 = yk.yk_persist_limit(ctypes.c_size_t(MAXP)); rc2 = yk.yk_window(sp(S_P), ctypes.c_void_p(ptr), ctypes.c_size_t(min(nb, MAXW)),
                                                                          ctypes.c_float(min(1.0, MAXP / max(1, min(nb, MAXW)))), 2, 1)
        assert rc1 == 0 and rc2 == 0, (rc1, rc2)
    else:
        rc2 = yk.yk_window(sp(S_P), ctypes.c_void_p(0), ctypes.c_size_t(0), ctypes.c_float(0.0), 0, 0)
        rc1 = yk.yk_persist_limit(ctypes.c_size_t(0)); assert rc1 == 0 and rc2 == 0, (rc1, rc2)

def sampler(stop, rows):
    p = subprocess.Popen(["nvidia-smi", "-i", os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0],
                          "--query-gpu=power.draw,clocks.sm,clocks_event_reasons.active", "--format=csv,noheader,nounits", "-lms", "100"],
                         stdout=subprocess.PIPE, text=True)
    for line in p.stdout:
        rows.append((time.time(), line.strip()))
        if stop.is_set(): break
    p.terminate()

SECS = float(os.environ.get("YL_SECS", "1.5"))
def arm(pre, pol, dk_, run_pre=True):
    set_policy(pol, pre) if run_pre else set_policy("base", pre)
    mode = 1 if pol == "evl" else 0
    fn = PRE[pre][0]
    with torch.cuda.stream(S_P): fn(mode); torch.cuda.synchronize()
    stop = threading.Event(); rows = []
    th = threading.Thread(target=sampler, args=(stop, rows), daemon=True); th.start(); time.sleep(0.25)
    pev, dev_ = [], []; t0 = time.time()
    while time.time() - t0 < SECS:
        busy = True
        if run_pre and sum(1 for (_, b) in pev[-4:] if not b.query()) < 2:
            e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
            with torch.cuda.stream(S_P): e0.record(S_P); fn(mode); e1.record(S_P)
            pev.append((e0, e1)); busy = False
        if dk_ != "none" and sum(1 for (_, b) in dev_[-4:] if not b.query()) < 2:
            e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
            with torch.cuda.stream(S_D): e0.record(S_D); dec_launch(dk_); e1.record(S_D)
            dev_.append((e0, e1)); busy = False
        if busy: time.sleep(0.00005)
    t1 = time.time(); torch.cuda.synchronize(); stop.set(); th.join(timeout=3)
    w = [r for (t, r) in rows if t0 + 0.2 <= t <= t1]
    ck = [float(r.split(",")[1]) for r in w if r]; pw = [float(r.split(",")[0]) for r in w if r]
    rs = sorted({r.split(",")[2].strip() for r in w if r})
    r = dict(pre=pre if run_pre else None, pol=pol, dec=dk_, sm_MHz=statistics.median(ck) if ck else None, power_W=statistics.mean(pw) if pw else None,
             reasons="|".join(rs))
    if run_pre:
        pe = pev[3:]; r.update(pre_us=statistics.median(x.elapsed_time(y) * 1e3 for x, y in pe), n_pre=len(pe))
    if dk_ != "none":
        de = dev_[2:]; dus = statistics.median(x.elapsed_time(y) * 1e3 for x, y in de)
        r.update(dec_us=dus, dec_GBs=dec_bytes(dk_) / dus / 1e3, n_dec=len(de))
    set_policy("base", pre)
    return r

if os.environ.get("YL_NCU") == "1":   # one call of each prefill kernel (solo) for ncu: L2 hit rate / DRAM bytes
    for pre in os.environ.get("YL_PRE", "reuse,fa3p,gemm").split(","):
        for pol in (["base", "evl"] if pre == "reuse" else ["base"]):
            fn = PRE[pre][0]
            with torch.cuda.stream(S_P):
                fn(1 if pol == "evl" else 0); torch.cuda.synchronize()
                torch.cuda.nvtx.range_push(f"{pre}|{pol}"); fn(1 if pol == "evl" else 0); torch.cuda.synchronize(); torch.cuda.nvtx.range_pop()
    print("yl2 ncu done", flush=True); sys.exit(0)
REPS = int(os.environ.get("YL_REPS", "3"))
PRES = os.environ.get("YL_PRE", "reuse,fa3p,gemm").split(",")
DECK = os.environ.get("YL_DEC", "none,sdef,scs,sef,fa3d").split(",")
f = open(os.path.join(a.out, "yl2.jsonl"), "a")
for rep in range(REPS):
    print(f"== rep {rep} {time.strftime('%T')}", flush=True)
    for dk_ in [d for d in DECK if d != "none"]:           # decode load alone
        r = dict(arm(PRES[0], "base", dk_, run_pre=False), rep=rep); print("arm " + json.dumps(r), flush=True); f.write(json.dumps(r) + "\n")
    for pre in PRES:
        pols = ["base", "win"] + (["evl"] if pre == "reuse" else [])
        cells = [(pol, d) for pol in pols for d in DECK]
        random.Random(rep * 31 + len(pre)).shuffle(cells)
        for pol, d in cells:
            r = dict(arm(pre, pol, d), rep=rep); print("arm " + json.dumps(r), flush=True); f.write(json.dumps(r) + "\n"); f.flush()
print("yl2 done", flush=True)
