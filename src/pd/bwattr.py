"""bwattr.py -- is BWA's prefill pacing a bandwidth effect? (2026-12-08; pre-registration docs/bandwidth-attribution-and-direct-control.md)
New file. Mechanics copied from x3_phase2.py (layer kernels), yld_lat.py (DeepGEMM fp8 path), pyhook43/mb_layer.py + vp_pace.cu (layer
pacing at the eager break: pace then mark), yld_g2b.py (green-context groups P92 / P64s / P40). Those files are not modified.

One Qwen3-30B-A3B layer per phase, no model load (random FP8 weights, real shapes):
  prefill layer(T) : per-token-group fp8 quant + DeepGEMM qkv [T x 2048] x [5120 x 2048]^T, FA3 varlen causal T (fresh sequence),
                     quant + DeepGEMM o [T x 4096] x [2048 x 4096]^T, Triton fused_moe fp8 w8a8 block 128 M = T (uniform top-8 routing)
  decode layer(bs) : the same at M = bs, FA3 decode with KV cache (ctx 2048, page 1 scattered), fused_moe with the real top-k dump
                     (tuned configs via SGLANG_MOE_CONFIG_DIR). Separate weights for the two phases.
Decode: CUDA graph of LD layers on a priority -1 stream (whole card), replayed back to back (<= 2 queued); a 1-thread stamp kernel
  before each layer and after the last writes %globaltimer into a device ring (tag = layer index).
Prefill units (each = one captured graph per layer; the host replays it, then launches pace + mark exactly as pyhook43 "layer" pacing;
  <= 4 layers in flight = VP_BWA_LEAD_K 4). Pace / mark stamp tags 100 (layer start), 101 (work end = sleep start), 102 (sleep end).
  P<T>    : real prefill layer
  LB<T>   : low-byte twin: identical layer, but fused_moe routes every token to experts 0..7 only (37.7 MB of expert weights, L2 resident):
            same kernels / grids / smem / FLOPs, far fewer DRAM bytes (manipulation check: ncu bytes)
  BT<T>   : byte twin: no compute; one k_bt launch per segment of the real layer (segments = runs of real kernels >= 20 us, from ncu),
            each moving the segment's DRAM bytes at the segment's alone rate (per-warp token bucket), 110 KB smem reserved per block
            (2 blocks / SM, short block life) so the SM carveout matches the real smem-heavy prefill kernels
  BTc05 / BTinf (T = 2048): the byte twin at half rate / unpaced (curve points)
  P<T>@K  : real prefill layer captured on a green-context stream of K SMs (P92 = groups 5..15, P64s = 0..7, P40 = 0..4, as yld_g2b),
            FA3 sm_margin = NSM - K, DeepGEMM num_sms = K at capture
Rungs: duty d in 1 / .85 / .70 / .55 / .40 (relative mode = vp_pace k_pace_rel = BWA pm rungs); byte-budget mode: sleep until
  mark + bytes_layer / R (R = 0.55 and 0.40 x the P2048 alone in-layer GB/s), the same absolute R for P2048 and P8192.
Per arm (BA_SECS s): stamps -> decode layer times (all / "on" = >= 90 % overlapped by prefill work / "off" = <= 10 %), exposure,
  prefill layers per s, busy fraction, realised duty; nvidia-smi SM clock / power / reasons (100 ms).
modes: --mode ncu      units once each, eagerly, inside NVTX "bw" (run under ncu; k_marker<<<uid>>> splits units)
       --mode ncuparse --csv FILE  -> OUT/ncu_units.json
       --mode main     the arm table (BA_SMOKE=1: short subset); --mode xcheck: subset with NVTX "arm/<label>" ranges (under nsys)
env: BA_LIB, VP_GC_LIB, X2_MODEL, VP_X4_TOPK, BA_NCU_JSON, BA_SECS, BA_REPS, BA_BUDGET_S, BA_SMOKE, BA_LD
"""
import argparse, collections, csv, ctypes, json, math, os, random, statistics as st, subprocess, sys, threading, time
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--mode", default="main"); ap.add_argument("--csv")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
T_START = time.time()
UNITS_NCU = {1: "P2048", 2: "P8192", 3: "LB2048", 4: "LB8192", 5: "D32", 6: "D128"}

def ncuparse(path, out):
    rows = list(csv.reader(open(path, errors="replace")))
    hi = next(i for i, r in enumerate(rows) if "Kernel Name" in r)
    h = rows[hi]; data = [r for r in rows[hi + 1:] if len(r) == len(h)]
    c = {k: h.index(k) for k in h}
    def num(r, k):
        try: return float(r[c[k]].replace(",", ""))
        except Exception: return float("nan")
    units, cur = {}, None
    for r in data:
        try: int(r[c["ID"]])
        except Exception: continue          # the units row
        nm = r[c["Kernel Name"]]
        if "k_marker" in nm:
            uid = int(num(r, "launch__grid_size")); cur = UNITS_NCU.get(uid); continue
        if cur is None: continue
        units.setdefault(cur, []).append(dict(name=nm[:80], rd=num(r, "dram__bytes_read.sum"), wr=num(r, "dram__bytes_write.sum"),
                                             dur_ns=num(r, "gpu__time_duration.sum"), l2hit=num(r, "lts__t_sector_hit_rate.pct"),
                                             grid=num(r, "launch__grid_size"), block=num(r, "launch__block_size"),
                                             smem=num(r, "launch__shared_mem_per_block_dynamic") + num(r, "launch__shared_mem_per_block_static"),
                                             occ=num(r, "sm__warps_active.avg.pct_of_peak_sustained_active")))
    res = {}
    for u, ks in units.items():
        b = sum(k["rd"] + k["wr"] for k in ks); d = sum(k["dur_ns"] for k in ks)
        l2 = sum(k["l2hit"] * (k["rd"] + k["wr"]) for k in ks if k["l2hit"] == k["l2hit"]) / max(1.0, b)
        res[u] = dict(kernels=ks, bytes=b, rd=sum(k["rd"] for k in ks), wr=sum(k["wr"] for k in ks), dur_ns=d, gbs=b / max(1.0, d),
                      l2hit_bytewt=l2)
        print(f"ncu {u}: {len(ks)} kernels, {b / 1e6:.1f} MB (rd {res[u]['rd'] / 1e6:.1f} wr {res[u]['wr'] / 1e6:.1f}), "
              f"{d / 1e3:.1f} us serial, {res[u]['gbs']:.0f} GB/s", flush=True)
        for k in ks: print(f"   {k['name'][:60]:60s} {k['dur_ns'] / 1e3:8.1f} us {(k['rd'] + k['wr']) / 1e6:8.1f} MB grid {k['grid']:.0f} "
                           f"smem {k['smem'] / 1024:.0f} KB occ {k['occ']:.0f}% l2hit {k['l2hit']:.0f}%", flush=True)
    json.dump(res, open(os.path.join(out, "ncu_units.json"), "w"), indent=1)
if a.mode == "ncuparse":
    ncuparse(a.csv, a.out); sys.exit(0)

import numpy as np
import torch
from torch.cuda.streams import ExternalStream
SMOKE = os.environ.get("BA_SMOKE", "0") == "1"
SECS = float(os.environ.get("BA_SECS", "0.25" if SMOKE else "0.8"))
REPS = int(os.environ.get("BA_REPS", "1" if SMOKE else "3"))
BUDGET = float(os.environ.get("BA_BUDGET_S", "200" if SMOKE else "560"))
LD = int(os.environ.get("BA_LD", "8"))
DUTIES = [1.0, 0.85, 0.70, 0.55, 0.40]
dev = torch.device("cuda", 0); torch.cuda.set_device(dev); NSM = torch.cuda.get_device_properties(0).multi_processor_count
LOG = open(os.path.join(a.out, f"ba_{a.mode}.jsonl"), "a")
def emit(d): LOG.write(json.dumps(d) + "\n"); LOG.flush(); print("res " + json.dumps(d), flush=True)
def stop(msg, code=8): print(f"STOP: {msg}", flush=True); emit(dict(kind="stop", msg=msg)); sys.exit(code)
def el(): return f"{time.time() - T_START:.0f}s"
lib = ctypes.CDLL(os.environ["BA_LIB"])
for f in ("ba_stamp", "ba_mark", "ba_pace", "ba_marker", "ba_bt", "ba_bt_setup", "ba_bt_occ", "ba_hostmapped"): getattr(lib, f).restype = ctypes.c_int
V = ctypes.c_void_p; U64 = ctypes.c_ulonglong
def sp(s): return V(s.cuda_stream)
def tp(t): return V(t.data_ptr())
def ck(rc, what):
    if rc != 0: stop(f"{what} rc {rc}", 9)

# ---------------- streams
S_DEC = torch.cuda.Stream(priority=-1); S_PRE = torch.cuda.Stream(priority=0)
print(f"{el()} NSM {NSM}, streams dec prio {S_DEC.priority} pre prio {S_PRE.priority}, smoke {SMOKE}, secs {SECS}, reps {REPS}, LD {LD}", flush=True)
GCS = {}
if a.mode in ("main", "xcheck"):
    gclib = ctypes.CDLL(os.environ.get("VP_GC_LIB", "vp_gc.so"))
    for nm, groups, dummy in (("P92", list(range(5, 16)), 0), ("P64s", list(range(8)), 14), ("P40", list(range(5)), 14)):
        A_ = (ctypes.c_int * len(groups))(*groups); B_ = (ctypes.c_int * 1)(dummy); o = (ctypes.c_ulonglong * 2)(); n = (ctypes.c_int * 2)()
        rc = gclib.vp_gc_streams(A_, len(groups), B_, 1, o, n)
        if rc != 0: stop(f"green context {nm} rc {rc}", 9)
        ids = (ctypes.c_int * 256)(); k = gclib.vp_gc_smids(ctypes.c_ulonglong(o[0]), ids, 256)
        GCS[nm] = dict(s=ExternalStream(stream_ptr=o[0], device=dev), nsm=int(n[0]), ids=sorted(ids[i] for i in range(min(k, 256))))
        print(f"green context {nm}: groups {groups} -> {n[0]} SM, measured {len(GCS[nm]['ids'])}", flush=True)
    if os.environ.get("BA_ARMSET") == "f":   # 12-08 SM floors (docs 5.5): decode contexts = exact complements of P92 / P64s / P40
        DGCS = {}
        for nm, groups, dummy in (("D40", list(range(5)), 14), ("D68", list(range(8, 16)), 0), ("D92", list(range(5, 16)), 0)):
            A_ = (ctypes.c_int * len(groups))(*groups); B_ = (ctypes.c_int * 1)(dummy); o = (ctypes.c_ulonglong * 2)(); n = (ctypes.c_int * 2)()
            rc = gclib.vp_gc_streams(A_, len(groups), B_, 1, o, n)
            if rc != 0: stop(f"green context {nm} rc {rc}", 9)
            ids = (ctypes.c_int * 256)(); k = gclib.vp_gc_smids(ctypes.c_ulonglong(o[0]), ids, 256)
            DGCS[nm] = dict(s=ExternalStream(stream_ptr=o[0], device=dev), nsm=int(n[0]), ids=sorted(ids[i] for i in range(min(k, 256))))
            print(f"decode green context {nm}: groups {groups} -> {n[0]} SM, measured {len(DGCS[nm]['ids'])}", flush=True)
        for pn, dn in (("P92", "D40"), ("P64s", "D68"), ("P40", "D92")):
            ov = set(GCS[pn]["ids"]) & set(DGCS[dn]["ids"])
            print(f"complement check {pn} / {dn}: {len(GCS[pn]['ids'])} + {len(DGCS[dn]['ids'])} SM, overlap {len(ov)}", flush=True)
            if ov: stop(f"{pn} and {dn} overlap on {len(ov)} SMs", 9)
        emit(dict(kind="dgcs", dgcs={k: dict(nsm=v["nsm"], ids=v["ids"]) for k, v in DGCS.items()}))
    emit(dict(kind="gcs", gcs={k: dict(nsm=v["nsm"], ids=v["ids"]) for k, v in GCS.items()}))

# ---------------- ring / pacing state
NR = 1 << 21
ring = torch.zeros(2 * NR, dtype=torch.int64, device=dev); ctr = torch.zeros(1, dtype=torch.int64, device=dev)
marks = torch.zeros(4, dtype=torch.int64, device=dev); sink = torch.zeros(4, dtype=torch.int32, device=dev)
cfg_h, cfg_d = V(), V(); ck(lib.ba_hostmapped(8, ctypes.byref(cfg_h), ctypes.byref(cfg_d)), "hostmapped")
CFG = (ctypes.c_ulonglong * 8).from_address(cfg_h.value)
def set_rung(mode, v): CFG[0] = int(mode); CFG[1] = int(max(0, v))
def stamp(s, tag): ck(lib.ba_stamp(sp(s), tp(ring), tp(ctr), U64(NR - 1), U64(tag)), "stamp")
def mark(s): ck(lib.ba_mark(sp(s), tp(marks), 0, tp(ring), tp(ctr), U64(NR - 1)), "mark")
def pace(s): ck(lib.ba_pace(sp(s), cfg_d, tp(marks), 0, tp(ring), tp(ctr), U64(NR - 1)), "pace")

# ---------------- model pieces
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
set_global_server_args_for_scheduler(ServerArgs(model_path=os.environ.get("X2_MODEL", f"/work/{os.environ.get('USER')}/models/Qwen3-30B-A3B-Instruct-2507-FP8")))
from sglang.srt.layers.moe.moe_runner import MoeRunnerConfig
from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import fused_moe
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sgl_kernel.flash_attn import flash_attn_with_kvcache, flash_attn_varlen_func
E, H, I, TOP, HQ, HK, D = 128, 2048, 768, 8, 32, 4, 128
gen = torch.Generator(device=dev); gen.manual_seed(5)
mcfg = MoeRunnerConfig(inplace=True)
def moe_w():
    return ((torch.randn(E, 2 * I, H, device=dev) * 0.05).to(torch.float8_e4m3fn), (torch.randn(E, H, I, device=dev) * 0.05).to(torch.float8_e4m3fn),
            torch.rand(E, 2 * I // 128, H // 128, device=dev) * 0.01, torch.rand(E, H // 128, I // 128, device=dev) * 0.01)
WP, WD = moe_w(), moe_w()
DG = None
try:
    import deep_gemm
    from sglang.srt.layers import deep_gemm_wrapper
    from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_group_quant_fp8, w8a8_block_fp8_matmul_deepgemm
    DG = deep_gemm
    UE8 = deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0
except Exception as ex:
    print(f"deep_gemm import FAILED {ex!r} -> bf16 torch.matmul fallback", flush=True)
class Gemm:
    def __init__(self, N, K):
        self.N, self.K = N, K
        if DG is not None:
            self.w = (torch.randn(N, K, device=dev) * 0.05).to(torch.float8_e4m3fn); self.ws = torch.rand(N // 128, K // 128, device=dev) * 0.01
        else:
            self.w = torch.randn(K, N, device=dev, dtype=torch.bfloat16) * 0.02
    def __call__(self, x):
        if DG is None: return x @ self.w
        xq, xs = sglang_per_token_group_quant_fp8(x, 128, column_major_scales=True, scale_tma_aligned=True, scale_ue8m0=UE8)
        return w8a8_block_fp8_matmul_deepgemm(xq, self.w, xs, self.ws, [128, 128], torch.bfloat16)
GP = (Gemm(5120, 2048), Gemm(2048, 4096)); GD = (Gemm(5120, 2048), Gemm(2048, 4096))
KEEP = []
def prefill_layer(T, lb=False, sm_margin=0):
    if lb: tk = torch.stack([torch.randperm(8, device=dev, generator=gen) for _ in range(T)]).to(torch.int32)
    else: tk = torch.stack([torch.randperm(E, device=dev, generator=gen)[:TOP] for _ in range(T)]).to(torch.int32)
    rp = StandardTopKOutput(topk_weights=torch.full((T, TOP), 1 / TOP, device=dev), topk_ids=tk, router_logits=torch.zeros(T, E, device=dev))
    x = torch.randn(T, H, device=dev, dtype=torch.bfloat16); ob = torch.randn(T, 4096, device=dev, dtype=torch.bfloat16)
    q = torch.randn(T, HQ, D, device=dev, dtype=torch.bfloat16); k = torch.randn(T, HK, D, device=dev, dtype=torch.bfloat16); v = torch.randn_like(k)
    cu = torch.tensor([0, T], device=dev, dtype=torch.int32)
    xm0 = torch.randn(T, H, device=dev, dtype=torch.bfloat16); xm = xm0.clone()
    KEEP.append((tk, rp, x, ob, q, k, v, cu, xm0, xm))
    def f():
        GP[0](x)
        flash_attn_varlen_func(q, k, v, cu, cu, max_seqlen_q=T, max_seqlen_k=T, softmax_scale=D ** -0.5, causal=True, sm_margin=sm_margin)
        GP[1](ob)
        xm.copy_(xm0); fused_moe(xm, WP[0], WP[1], rp, moe_runner_config=mcfg, use_fp8_w8a8=True, w1_scale=WP[2], w2_scale=WP[3], block_shape=[128, 128])
    return f
CTX = 2048
tk_dump = torch.load(os.environ.get("VP_X4_TOPK", f"/work/{os.environ.get('USER')}/vp/pqf_846929/topk/topk_ids_layer3_idx0.pt")).to(dev).to(torch.int32)
def decode_layer(bs, sm_margin=0):
    rd = StandardTopKOutput(topk_weights=torch.full((bs, TOP), 1 / TOP, device=dev), topk_ids=tk_dump[:bs].contiguous(),
                            router_logits=torch.zeros(bs, E, device=dev))
    kc = torch.randn(bs * CTX + 8, 1, HK, D, device=dev, dtype=torch.bfloat16); vc = torch.randn_like(kc)
    pt = torch.randperm(bs * CTX, device=dev).to(torch.int32).view(bs, CTX)
    qd = torch.randn(bs, 1, HQ, D, device=dev, dtype=torch.bfloat16); sl = torch.full((bs,), CTX, device=dev, dtype=torch.int32)
    x = torch.randn(bs, H, device=dev, dtype=torch.bfloat16); ob = torch.randn(bs, 4096, device=dev, dtype=torch.bfloat16)
    xm0 = torch.randn(bs, H, device=dev, dtype=torch.bfloat16); xm = xm0.clone()
    KEEP.append((rd, kc, vc, pt, qd, sl, x, ob, xm0, xm))
    def f():
        GD[0](x)
        flash_attn_with_kvcache(q=qd, k_cache=kc, v_cache=vc, page_table=pt, cache_seqlens=sl, max_seqlen_q=1, softmax_scale=D ** -0.5, causal=True, sm_margin=sm_margin)
        GD[1](ob)
        xm.copy_(xm0); fused_moe(xm, WD[0], WD[1], rd, moe_runner_config=mcfg, use_fp8_w8a8=True, w1_scale=WD[2], w2_scale=WD[3], block_shape=[128, 128])
    return f
BSS = [128] if SMOKE else [32, 128]
TS = [2048] if SMOKE else [2048, 8192]

# ---------------- ncu mode
if a.mode == "ncu":
    fns = {"P2048": prefill_layer(2048), "P8192": prefill_layer(8192), "LB2048": prefill_layer(2048, lb=True), "LB8192": prefill_layer(8192, lb=True),
           "D32": decode_layer(32), "D128": decode_layer(128)}
    s = torch.cuda.current_stream()
    for _ in range(2):
        for f in fns.values(): f()
    torch.cuda.synchronize()
    torch.cuda.nvtx.range_push("bw")
    for uid, nm in UNITS_NCU.items():
        ck(lib.ba_marker(sp(s), uid, tp(sink)), "marker"); fns[nm](); torch.cuda.synchronize()
    ck(lib.ba_marker(sp(s), 99, tp(sink)), "marker"); torch.cuda.synchronize()
    torch.cuda.nvtx.range_pop(); print("bwattr ncu done", flush=True); sys.exit(0)

# ---------------- main / xcheck: build units
NCU = json.load(open(os.environ["BA_NCU_JSON"])) if os.environ.get("BA_NCU_JSON") and os.path.exists(os.environ["BA_NCU_JSON"]) else None
if NCU is None: stop("no ncu_units.json (BA_NCU_JSON) -> byte twins cannot be built", 9)
def capture(fn, s, warm=3):
    with torch.cuda.stream(s):
        for _ in range(warm): fn()
    torch.cuda.synchronize(); g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(s):
        with torch.cuda.graph(g, stream=s): fn()
    torch.cuda.synchronize(); return g
t0 = time.time()
DEC = {}
for bs in BSS:
    f = decode_layer(bs)
    def dgraph(f=f):
        s = torch.cuda.current_stream()
        for i in range(LD): stamp(s, i); f()
        stamp(s, LD)
    DEC[bs] = capture(dgraph, S_DEC)
DECG = {}   # (bs, decode context) -> graph captured on that context's stream (set f)
if os.environ.get("BA_ARMSET") == "f":
    for bs in BSS:
        for dn, gc in DGCS.items():
            f = decode_layer(bs, sm_margin=NSM - gc["nsm"])
            def dgraph(f=f):
                s = torch.cuda.current_stream()
                for i in range(LD): stamp(s, i); f()
                stamp(s, LD)
            if DG is not None: DG.set_num_sms(gc["nsm"])
            DECG[(bs, dn)] = capture(dgraph, gc["s"])
            if DG is not None: DG.set_num_sms(NSM)
print(f"{el()} decode graphs {list(DEC)} + {list(DECG)} ({time.time() - t0:.1f} s)", flush=True)
# decode graph alone time (one graph = LD layers): the Y-rung yield length (one decode step of this microbench)
def dec_alone_ns(bs, n=20):
    with torch.cuda.stream(S_DEC):
        for _ in range(3): DEC[bs].replay()
        e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True); e0.record(S_DEC)
        for _ in range(n): DEC[bs].replay()
        e1.record(S_DEC)
    e1.synchronize(); return int(e0.elapsed_time(e1) / n * 1e6)
DEC_NS = {bs: dec_alone_ns(bs) for bs in BSS}; print(f"decode graph alone ns {DEC_NS}", flush=True)
# byte-twin kernel geometry
BT_SMEM, BT_THR = 110 * 1024, 512
ck(lib.ba_bt_setup(BT_SMEM), "bt setup"); BT_OCC = lib.ba_bt_occ(BT_THR, BT_SMEM); BT_RES = BT_OCC * NSM
BTBUF = torch.empty(4 << 30, dtype=torch.uint8, device=dev); BTBUF.random_(0, 255); BT_MASK16 = (BTBUF.numel() // 16) - 1
print(f"byte twin: {BT_OCC} blocks/SM x {BT_THR} thr, {BT_SMEM // 1024} KB smem -> {BT_RES} resident blocks", flush=True)
BT_OFF = [0]
def bt_segments(unit, scale=1.0, unpaced=False, min_ns=20_000):
    """runs of consecutive real kernels (>= min_ns each) -> (bytes, ns) segments of the ncu alone timeline."""
    segs, b, d = [], 0.0, 0.0
    for k in NCU[unit]["kernels"]:
        b += k["rd"] + k["wr"]; d += k["dur_ns"]
        if d >= min_ns: segs.append((b, d)); b, d = 0.0, 0.0
    if d > 0: segs.append((b, d)) if not segs else segs.__setitem__(-1, (segs[-1][0] + b, segs[-1][1] + d))
    out = []
    for (b, d) in segs:
        n16 = max(128, int(b / 16) // 128 * 128); rate = b / d * scale     # B / ns
        waves = max(1, min(8, int(round(d / scale / 40_000))))
        q = 0 if unpaced or rate <= 0 else int(2048 * BT_RES * (BT_THR // 32) / rate)
        out.append(dict(n16=n16, grid=waves * BT_RES, q=q, bytes=n16 * 16, ns=d / scale))
    return out
def bt_fn(segs, noload=0):
    def f():
        s = torch.cuda.current_stream()
        for g in segs:
            ck(lib.ba_bt(sp(s), g["grid"], BT_THR, BT_SMEM, tp(BTBUF), U64(g["n16"]), U64(BT_OFF[0]), U64(BT_MASK16), U64(g["q"]), tp(sink),
                         ctypes.c_int(noload)), "bt")
            BT_OFF[0] = (BT_OFF[0] + g["n16"] + 4096) & BT_MASK16
    return f
UNITS = {}   # name -> dict(g, s, bytes, kind, T)
def add_unit(name, fn, s, nbytes, T, kind, nsm=NSM):
    t1 = time.time(); g = capture(fn, s); UNITS[name] = dict(g=g, s=s, bytes=nbytes, T=T, kind=kind, nsm=nsm)
    print(f"{el()} unit {name}: {nbytes / 1e6:.1f} MB/layer, capture {time.time() - t1:.1f} s", flush=True)
for T in TS:
    add_unit(f"P{T}", prefill_layer(T), S_PRE, NCU[f"P{T}"]["bytes"], T, "P")
    add_unit(f"LB{T}", prefill_layer(T, lb=True), S_PRE, NCU[f"LB{T}"]["bytes"], T, "LB")
    for gnm, gc in GCS.items():
        if (SMOKE and gnm != "P40") or os.environ.get("BA_ARMSET") == "z" or (os.environ.get("BA_ARMSET") == "r" and T != 2048): continue
        if DG is not None: DG.set_num_sms(gc["nsm"])
        add_unit(f"P{T}@{gnm}", prefill_layer(T, sm_margin=NSM - gc["nsm"]), gc["s"], NCU[f"P{T}"]["bytes"], T, "SM", gc["nsm"])
        if DG is not None: DG.set_num_sms(NSM)
# alone layer time of each unit (eager loop of graph replays; sanity + byte-budget periods)
def unit_alone_ms(u, n=12):
    s = u["s"]
    with torch.cuda.stream(s):
        for _ in range(3): u["g"].replay()
        e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True); e0.record(s)
        for _ in range(n): u["g"].replay()
        e1.record(s)
    e1.synchronize(); return e0.elapsed_time(e1) / n
# byte twins: the ncu timeline is slower than the graph replay (smoke 991215: BT / P alone time 1.35), so the segment rates are scaled
# until the twin's alone layer time matches the real layer's (damped fixed point, <= 4 steps, target +-5 %; steps logged).
BTSCALE = {}
for T in TS:
    pa = unit_alone_ms(UNITS[f"P{T}"]); sc = NCU[f"P{T}"]["dur_ns"] / (pa * 1e6); steps = []
    for it in range(4):
        segs = bt_segments(f"P{T}", sc); add_unit(f"BT{T}", bt_fn(segs), S_PRE, sum(x["bytes"] for x in segs), T, "BT")
        r = unit_alone_ms(UNITS[f"BT{T}"]) / pa; steps.append(dict(scale=sc, ratio=r))
        if abs(r - 1) <= 0.05: break
        sc *= r ** 0.8
    BTSCALE[T] = sc; emit(dict(kind="btsegs", unit=f"BT{T}", segs=segs, calib=steps))
if not SMOKE:
    for nm, sc, unp in (("BTc05", 0.5 * BTSCALE[2048], False), ("BTinf", BTSCALE[2048], True)):
        segs = bt_segments("P2048", sc, unp); add_unit(nm, bt_fn(segs), S_PRE, sum(x["bytes"] for x in segs), 2048, "BT")
ARMSET = os.environ.get("BA_ARMSET", "")
if ARMSET in ("z", "r"):   # 12-08 no-load control (docs section 5.3): byte twins with identical grid / smem / pacing / block life, no loads
    for nm, T, sc in (("BTZ2048", 2048, BTSCALE[2048]), ("BTZc05", 2048, 0.5 * BTSCALE[2048]), ("BTZ8192", 8192, BTSCALE[8192])):
        segs = bt_segments(f"P{T}", sc); add_unit(nm, bt_fn(segs, 1), S_PRE, 0.0, T, "BTZ")
for nm, u in UNITS.items():
    u["alone_ms"] = unit_alone_ms(u); u["gbs_alone"] = u["bytes"] / (u["alone_ms"] * 1e6)
    print(f"unit {nm}: alone {u['alone_ms']:.3f} ms/layer, {u['gbs_alone']:.0f} GB/s", flush=True)
emit(dict(kind="units", units={k: {x: y for x, y in v.items() if x not in ("g", "s")} for k, v in UNITS.items()}, deep_gemm=DG is not None,
          bt_res=BT_RES))
# manipulation checks (recorded; smoke stops on gross failure)
for T in TS:
    rb = UNITS[f"BT{T}"]["alone_ms"] / UNITS[f"P{T}"]["alone_ms"]; rl = NCU[f"LB{T}"]["bytes"] / NCU[f"P{T}"]["bytes"]
    emit(dict(kind="manip", T=T, bt_time_ratio=rb, lb_byte_ratio=rl, lb_time_ratio=UNITS[f"LB{T}"]["alone_ms"] / UNITS[f"P{T}"]["alone_ms"]))
    if SMOKE and not (0.6 <= rb <= 1.6): stop(f"byte twin BT{T} alone time ratio {rb:.2f} outside 0.6-1.6")
R_P = UNITS["P2048"]["gbs_alone"]          # GB/s (= B/ns)
BB = {"bb55": 0.55 * R_P, "bb40": 0.40 * R_P}

# ---------------- nvidia-smi sampler
SMI = []
def sampler():
    p = subprocess.Popen(["nvidia-smi", "-i", os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0],
                          "--query-gpu=power.draw,clocks.sm,clocks_event_reasons.active", "--format=csv,noheader,nounits", "-lms", "100"],
                         stdout=subprocess.PIPE, text=True)
    for line in p.stdout: SMI.append((time.time(), line.strip()))
threading.Thread(target=sampler, daemon=True).start()
def smi_window(t0, t1):
    pw, ckl, rs = [], [], set()
    for (t, r) in list(SMI):
        if t0 <= t <= t1 and r:
            try: x = [v.strip() for v in r.split(",")]; pw.append(float(x[0])); ckl.append(float(x[1])); rs.add(x[2])
            except Exception: pass
    return dict(pw=st.mean(pw) if pw else None, clk=st.median(ckl) if ckl else None, clk_min=min(ckl) if ckl else None, reasons=sorted(rs))

# ---------------- one arm
def analyze(n):
    n = min(n, NR); r = ring[: 2 * n].view(n, 2).cpu().numpy(); o = np.argsort(r[:, 0], kind="stable"); t = r[o, 0].astype(np.float64); tag = r[o, 1]
    if n < 4: return dict(err="few stamps")
    W0 = t[0] + 0.15 * (t[-1] - t[0]); W1 = t[-1] - 0.05 * (t[-1] - t[0]); win = W1 - W0
    res = dict(win_ms=win / 1e6)
    # prefill busy / sleep intervals (single stream: 100 -> 101 -> 102 -> 100 ...)
    pm = tag >= 100; pt, pg = t[pm], tag[pm]
    bs_, be_, ss_, se_ = [], [], [], []
    for i in range(len(pg) - 1):
        if pg[i] == 100 and pg[i + 1] == 101: bs_.append(pt[i]); be_.append(pt[i + 1])
        elif pg[i] == 101 and pg[i + 1] == 102: ss_.append(pt[i]); se_.append(pt[i + 1])
    bs_, be_ = np.array(bs_), np.array(be_); ss_, se_ = np.array(ss_), np.array(se_)
    if len(bs_):
        inw = (bs_ >= W0) & (bs_ < W1); busy = np.clip(np.minimum(be_, W1) - np.maximum(bs_, W0), 0, None).sum()
        slp = np.clip(np.minimum(se_, W1) - np.maximum(ss_, W0), 0, None).sum() if len(ss_) else 0.0
        res.update(pre_layers=int(inw.sum()), pre_rate=inw.sum() / (win / 1e9), pre_busy_frac=busy / win,
                   pre_duty=busy / max(1.0, busy + slp), pre_work_med_us=float(np.median(be_[inw] - bs_[inw]) / 1e3) if inw.any() else None)
    # decode layer intervals
    dm = tag < 100; dt, dg = t[dm], tag[dm]
    ok = (dg[:-1] + 1 == dg[1:]) & (dg[:-1] < LD)
    a0, a1 = dt[:-1][ok], dt[1:][ok]; sel = (a0 >= W0) & (a1 <= W1); a0, a1 = a0[sel], a1[sel]
    if len(a0):
        dur = a1 - a0
        if len(bs_):
            cum = np.concatenate([[0.0], np.cumsum(be_ - bs_)])
            def B(x):   # busy time in (-inf, x]
                k = np.searchsorted(bs_, x, side="right") - 1
                kk = np.clip(k, 0, len(bs_) - 1)
                part = np.where(k >= 0, np.clip(np.minimum(x, be_[kk]) - bs_[kk], 0, None), 0.0)
                return np.where(k >= 0, cum[kk], 0.0) + part
            ov = (B(a1) - B(a0)) / dur
        else: ov = np.zeros_like(dur)
        on, off = ov >= 0.9, ov <= 0.1
        q = lambda x: dict(n=int(len(x)), mean=float(x.mean() / 1e3), med=float(np.median(x) / 1e3)) if len(x) else dict(n=0, mean=None, med=None)
        li = dg[:-1][ok][sel]; pc = lambda x: [float(np.percentile(x, k) / 1e3) for k in (10, 25, 50, 75, 90)] if len(x) else None
        res.update(on_pct=pc(dur[on]), on_by_idx=[float(dur[on & (li == k)].mean() / 1e3) if (on & (li == k)).any() else None for k in range(LD)])
        res.update(dec_n=int(len(dur)), dec_mean_us=float(dur.mean() / 1e3), dec_med_us=float(np.median(dur) / 1e3),
                   dec_p99_us=float(np.percentile(dur, 99) / 1e3), dec_rate=len(dur) / (win / 1e9), exposure=float((ov * dur).sum() / dur.sum()),
                   on=q(dur[on]), off=q(dur[off]), mid=q(dur[~on & ~off]))
    return res
def run_arm(label, bs, unit, mode=0, val=0, rep=0, secs=None, nvtx=False, dvar=None):
    secs = secs or SECS
    torch.cuda.synchronize(); ctr.zero_(); torch.cuda.synchronize(); set_rung(mode, val)
    stop_ev = threading.Event(); err = []
    def dec_loop():
        try:
            q = collections.deque(); g = DEC[bs]; sd = S_DEC; yk = 0; nrep = 0
            if dvar and dvar.startswith("D"): g = DECG[(bs, dvar)]; sd = DGCS[dvar]["s"]
            elif dvar and dvar.startswith("Y"): yk = int(dvar[1:])
            with torch.cuda.stream(sd):
                while not stop_ev.is_set():
                    g.replay(); nrep += 1
                    if yk and nrep % yk == 0: ck(lib.ba_sleep(sp(sd), U64(DEC_NS[bs])), "sleep")   # yield one decode step after every yk
                    e = torch.cuda.Event(); e.record(sd); q.append(e)
                    if len(q) > 2: q.popleft().synchronize()
        except Exception as ex: err.append(repr(ex))
    def pre_loop():
        try:
            u = UNITS[unit]; s = u["s"]; g = u["g"]; q = collections.deque()
            with torch.cuda.stream(s):
                mark(s)
                while not stop_ev.is_set():
                    g.replay(); pace(s); mark(s); e = torch.cuda.Event(); e.record(s); q.append(e)
                    if len(q) > 4: q.popleft().synchronize()
        except Exception as ex: err.append(repr(ex))
    ths = ([threading.Thread(target=dec_loop)] if bs else []) + ([threading.Thread(target=pre_loop)] if unit else [])
    if nvtx: torch.cuda.nvtx.range_push(f"arm/{label}")
    h0 = time.time(); [t.start() for t in ths]; time.sleep(secs); stop_ev.set(); [t.join() for t in ths]; h1 = time.time()
    torch.cuda.synchronize()
    if nvtx: torch.cuda.nvtx.range_pop()
    n = int(ctr.item()); res = analyze(n)
    d = dict(kind="arm", label=label, rep=rep, bs=bs, unit=unit, mode=mode, val=val, dvar=dvar, stamps=n, err=err, **res, **smi_window(h0 + 0.15 * secs, h1))
    emit(d); return d

def arm_list_z(rep):
    us = ["P2048", "LB2048", "BT2048", "BTZ2048", "BTc05", "BTZc05", "P8192", "BT8192", "BTZ8192"]
    arms = [(f"{u}|d1.00|bs{bs}", bs, u, 0, 0) for bs in BSS for u in us]
    arms += [(f"{u}|d0.55|bs{bs}", bs, u, 0, round((1 / 0.55 - 1) * 65536)) for bs in BSS for u in ("P2048", "BT2048", "BTZ2048")]
    allr = arms + [(f"{u}|alone", None, u, 0, 0) for u in us]; random.Random(2000 + rep).shuffle(allr)
    out = []; refs = [(f"D|bs{bs}", bs, None, 0, 0) for bs in BSS]
    for i, x in enumerate(allr):
        if i % 8 == 0: out += refs
        out.append(x)
    return out + refs
def arm_list_r(rep):   # 12-08 rerun of the T=2048 duty / SM-cap cells (docs section 5.4), 5 reps
    arms = []
    for bs in BSS:
        arms += [(f"P2048|d{dd:.2f}|bs{bs}", bs, "P2048", 0, 0 if dd >= 1 else round((1 / dd - 1) * 65536)) for dd in DUTIES]
        arms += [(f"P2048@{g}|d1.00|bs{bs}", bs, f"P2048@{g}", 0, 0) for g in GCS if f"P2048@{g}" in UNITS]
        arms += [(f"{u}|d1.00|bs{bs}", bs, u, 0, 0) for u in ("LB2048", "BT2048", "BTZ2048", "P8192")]
    alone = [(f"P2048|d{dd:.2f}|alone", None, "P2048", 0, 0 if dd >= 1 else round((1 / dd - 1) * 65536)) for dd in DUTIES]
    alone += [(f"{u}|alone", None, u, 0, 0) for u in UNITS if u.startswith("P2048@") or u in ("LB2048", "BT2048", "BTZ2048", "P8192")]
    allr = arms + alone; random.Random(3000 + rep).shuffle(allr)
    out = []; refs = [(f"D|bs{bs}", bs, None, 0, 0) for bs in BSS]
    for i, x in enumerate(allr):
        if i % 8 == 0: out += refs
        out.append(x)
    return out + refs
def arm_list_f(rep):   # 12-08 SM floors (docs section 5.5)
    arms = []
    for bs in BSS:
        for T in TS:
            arms += [(f"P{T}|d{dd:.2f}|bs{bs}", bs, f"P{T}", 0, 0 if dd >= 1 else round((1 / dd - 1) * 65536)) for dd in DUTIES]
            for pn, dn in (("P92", "D40"), ("P64s", "D68"), ("P40", "D92")):
                arms.append((f"P{T}@{pn}|dfull|bs{bs}", bs, f"P{T}@{pn}", 0, 0))             # decode floor, decode whole card
                arms.append((f"P{T}@{pn}|{dn}|bs{bs}", bs, f"P{T}@{pn}", 0, 0, dn))          # decode floor, hard partition
                arms.append((f"P{T}|{dn}|bs{bs}", bs, f"P{T}", 0, 0, dn))                    # prefill floor: decode confined, prefill whole card
            arms += [(f"P{T}|Y{k}|bs{bs}", bs, f"P{T}", 0, 0, f"Y{k}") for k in (1, 2, 4)]
    alone = [(f"P{T}|d{dd:.2f}|alone", None, f"P{T}", 0, 0 if dd >= 1 else round((1 / dd - 1) * 65536)) for T in TS for dd in DUTIES]
    alone += [(f"P{T}@{pn}|alone", None, f"P{T}@{pn}", 0, 0) for T in TS for pn in ("P92", "P64s", "P40")]
    alone += [(f"Dc|bs{bs}|{dn}", bs, None, 0, 0, dn) for bs in BSS for dn in ("D40", "D68", "D92")]
    allr = arms + alone; random.Random(4000 + rep).shuffle(allr)
    out = []; refs = [(f"D|bs{bs}", bs, None, 0, 0) for bs in BSS]
    for i, x in enumerate(allr):
        if i % 8 == 0: out += refs
        out.append(x)
    return out + refs
def arm_list(rep):
    if ARMSET == "f": return arm_list_f(rep)
    if ARMSET == "z": return arm_list_z(rep)
    if ARMSET == "r": return arm_list_r(rep)
    arms = []
    for bs in BSS:
        for T in TS:
            for fam in ("P", "LB", "BT"):
                for dd in ([1.0, 0.55] if SMOKE and fam == "P" else [1.0] if SMOKE else DUTIES):
                    arms.append((f"{fam}{T}|d{dd:.2f}|bs{bs}", bs, f"{fam}{T}", 0, 0 if dd >= 1 else round((1 / dd - 1) * 65536)))
            for bb, R in BB.items():
                if SMOKE and bb != "bb40": continue
                arms.append((f"P{T}|{bb}|bs{bs}", bs, f"P{T}", 1, UNITS[f"P{T}"]["bytes"] / R))
            for gnm in GCS:
                if f"P{T}@{gnm}" in UNITS: arms.append((f"P{T}@{gnm}|d1.00|bs{bs}", bs, f"P{T}@{gnm}", 0, 0))
        if not SMOKE:
            for nm in ("BTc05", "BTinf"): arms.append((f"{nm}|d1.00|bs{bs}", bs, nm, 0, 0))
    alone = [(f"{nm}|alone", None, nm, 0, 0) for nm in UNITS]
    for T in TS:
        for bb, R in BB.items():
            if SMOKE and bb != "bb40": continue
            alone.append((f"P{T}|{bb}|alone", None, f"P{T}", 1, UNITS[f"P{T}"]["bytes"] / R))
        if not SMOKE: alone += [(f"P{T}|d{dd:.2f}|alone", None, f"P{T}", 0, round((1 / dd - 1) * 65536)) for dd in DUTIES[1:]]
    allr = arms + alone; random.Random(1000 + rep).shuffle(allr)
    out = []; refs = [(f"D|bs{bs}", bs, None, 0, 0) for bs in BSS]
    for i, x in enumerate(allr):
        if i % 12 == 0: out += refs
        out.append(x)
    return out + refs

if a.mode == "xcheck":
    T = 2048; bs = 128
    for x in [(f"D|bs{bs}", bs, None, 0, 0), (f"P{T}|alone", None, f"P{T}", 0, 0), (f"BT{T}|alone", None, f"BT{T}", 0, 0),
              (f"LB{T}|alone", None, f"LB{T}", 0, 0), (f"P8192|alone", None, "P8192", 0, 0),
              (f"P{T}|d1.00|bs{bs}", bs, f"P{T}", 0, 0), (f"P{T}|d0.55|bs{bs}", bs, f"P{T}", 0, round((1 / 0.55 - 1) * 65536)),
              (f"BT{T}|d1.00|bs{bs}", bs, f"BT{T}", 0, 0), (f"LB{T}|d1.00|bs{bs}", bs, f"LB{T}", 0, 0), (f"P{T}@P40|d1.00|bs{bs}", bs, f"P{T}@P40", 0, 0)]:
        if x[2] is None or x[2] in UNITS: run_arm(*x, rep=0, secs=1.5, nvtx=True)
    print("bwattr xcheck done", flush=True); sys.exit(0)

# smoke checks on the first block, then the table
for rep in range(REPS):
    L = arm_list(rep); print(f"{el()} rep {rep}: {len(L)} arms", flush=True)
    for x in L:
        if time.time() - T_START > BUDGET: print(f"{el()} budget reached, stop at rep {rep}", flush=True); break
        d = run_arm(*x[:5], rep=rep, dvar=x[5] if len(x) > 5 else None)
        if d["err"]: stop(f"arm {x[0]} error {d['err']}")
        if x[1] and not d.get("dec_n"): stop(f"arm {x[0]}: no decode layers")
        if x[2] and not d.get("pre_layers"): stop(f"arm {x[0]}: no prefill layers")
    else:
        continue
    break
if SMOKE:
    pa = [json.loads(l) for l in open(os.path.join(a.out, "ba_main.jsonl")) if '"kind": "arm"' in l]
    da = [x for x in pa if x["label"] == "P2048|d0.55|bs128"]
    if da: print(f"smoke: P2048 d0.55 realised duty {da[0].get('pre_duty')}", flush=True)
print(f"{el()} bwattr main done", flush=True)
