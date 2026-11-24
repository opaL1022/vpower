"""x3_moe.py -- X3 (cont.) stage 3: push the decode fused_moe GEMMs (Qwen3-30B-A3B, bs=128, up and down) towards the
per-SM read cap inside a 40-SM green context, at the Triton level only:
  (1) config sweep that raises bytes in flight per CTA / per SM (BLOCK_N, BLOCK_K, num_stages, num_warps, TMA);
  (2) an L2 prefetch inside the kernel: CTA `pid` issues cp.async.bulk.prefetch.L2 for the whole weight tile that CTA
      `pid + PF_AHEAD` will read (B[e2, n2*BN:(n2+1)*BN, :] is one contiguous block because K is the innermost dim).
      The kernel is SGLang's own fused_moe_kernel source with only that block inserted (patched at import time; the
      math is untouched, so outputs must be bitwise identical to the same config without prefetch).
Control = the tuned config the serving arms use (moecfg_gc6b_dec, M=128): up BM16 BN128 BK128 w4 s3 TMA,
down BM16 BN128 BK64 w4 s3 TMA. Timed per GEMM kernel only (A is pre-quantized, so invoke launches just the Triton
kernel), eager on the green-context stream, L2 flushed and the stream queued ahead (torch.cuda._sleep) before each rep.
usage: python x3_moe.py --out DIR [--ncu LIST.json]   (LIST = [[gemm, cfg_name, nsm], ...] to run once each under NVTX)
"""
import argparse, ctypes, importlib.util, inspect, json, os, statistics, sys, time, traceback
import torch
from torch.cuda.streams import ExternalStream

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--ncu", default="")
ap.add_argument("--reps", type=int, default=25)
ap.add_argument("--ws", action="store_true", help="warp_specialize K loop variants vs control")
ap.add_argument("--v2", action="store_true", help="N_TILES / in-loop prefetch variants vs control at 24/40/48/132 SM")
ap.add_argument("--verify", action="store_true", help="only: masked up / full down comparisons of the finalists at 24/40/48 SM")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
dev = torch.device("cuda")
lib = ctypes.CDLL(os.environ.get("VP_GC_LIB", "vp_gc.so"))
STREAMS = {}
def gc_stream(nsm):
    if nsm in STREAMS: return STREAMS[nsm]
    if nsm >= 132: STREAMS[nsm] = torch.cuda.Stream(); return STREAMS[nsm]
    k = nsm // 8
    for ng in (15, 16, 17):
        gd = list(range(k)); gp = [g for g in range(k, ng + 1)]
        A = (ctypes.c_int * len(gp))(*gp); B = (ctypes.c_int * len(gd))(*gd)
        out = (ctypes.c_ulonglong * 2)(); sms = (ctypes.c_int * 2)()
        if lib.vp_gc_streams(A, len(gp), B, len(gd), out, sms) == 0: break
    assert int(sms[1]) == nsm, (nsm, sms[1])
    STREAMS[nsm] = ExternalStream(stream_ptr=out[1], device=dev); return STREAMS[nsm]

from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
set_global_server_args_for_scheduler(ServerArgs(model_path=os.environ.get("X2_MODEL", "/work/<user>/models/Qwen3-30B-A3B-Instruct-2507-FP8")))
import triton, triton.language as tl
import sglang.kernels.ops.moe.fused_moe_triton_kernels as K
from sglang.srt.layers.moe.moe_runner.triton_utils.moe_align_block_size import moe_align_block_size
from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_group_quant_fp8

# ---------------------------------------------------------------- prefetch kernel = SGLang source + one block
src = inspect.getsource(K.fused_moe_kernel.fn)
anchor_sig = "    GDC_EARLY: tl.constexpr = False,\n"
anchor_body = "    num_tokens_post_padded = tl.load(num_tokens_post_padded_ptr)\n"
assert src.count(anchor_sig) == 1 and src.count(anchor_body) == 1, "fused_moe_kernel source changed"
PF_BLOCK = '''    if PF_AHEAD > 0:
        # X3: prefetch the weight tile CTA pid+PF_AHEAD will read (GROUP_SIZE_M == 1 ordering)
        pf_pid = pid + PF_AHEAD
        pf_m = pf_pid // num_pid_n
        pf_n = pf_pid % num_pid_n
        if pf_m * BLOCK_SIZE_M < num_tokens_post_padded:
            pf_e = tl.load(expert_ids_ptr + pf_m)
            if pf_e >= 0:
                pf_chunk = (BLOCK_SIZE_N * K) // PF_LANES
                pf_base = b_ptr + pf_e.to(tl.int64) * stride_be + (pf_n * BLOCK_SIZE_N).to(tl.int64) * stride_bn
                pf_ptrs = pf_base + tl.arange(0, PF_LANES).to(tl.int64) * pf_chunk
                pf_sz = tl.full([PF_LANES], 0, tl.int32) + pf_chunk
                tl.inline_asm_elementwise("cp.async.bulk.prefetch.L2.global [$1], $2; mov.u32 $0, 0;", "=r,l,r",
                                          [pf_ptrs, pf_sz], dtype=tl.int32, is_pure=False, pack=1)
'''
src2 = src.replace("def fused_moe_kernel(", "def fused_moe_kernel_pf(")
src2 = src2.replace(anchor_sig, anchor_sig + "    PF_AHEAD: tl.constexpr = 0,\n    PF_LANES: tl.constexpr = 128,\n")
src2 = src2.replace(anchor_body, anchor_body + PF_BLOCK)
modf = os.path.join(a.out, "x3_moe_pfkernel.py")
with open(modf, "w") as f:
    f.write("import triton\nimport triton.language as tl\n"
            "from sglang.kernels.ops.moe.fused_moe_triton_kernels import write_zeros_to_output\n\n" + src2)
spec = importlib.util.spec_from_file_location("x3_moe_pfkernel", modf); PFM = importlib.util.module_from_spec(spec)
spec.loader.exec_module(PFM)
ORIG = K.fused_moe_kernel

# ---------------------------------------------------------------- v2 kernel: N_TILES sub-tiles per CTA + in-K-loop prefetch
LPF_PRE = """    if LPF > 0:
        # X3 v2: target for the in-loop prefetch of the LAST sub-tile = first sub-tile of CTA pid+LPF
        pf_pid = pid + LPF
        pf_m = pf_pid // num_pid_n
        pf_nb = pf_pid % num_pid_n
        pf_ok0 = pf_m * BLOCK_SIZE_M < num_tokens_post_padded
        pf_e0 = tl.load(expert_ids_ptr + pf_m, mask=pf_ok0, other=-1)
        pf_ok0 = pf_ok0 & (pf_e0 >= 0)
        pf_base0 = b_ptr + pf_e0.to(tl.int64) * stride_be + (pf_nb * N_TILES * BLOCK_SIZE_N).to(tl.int64) * stride_bn
"""
LPF_LOOP = """            if LPF > 0:
                lpf_piece = (BLOCK_SIZE_N * BLOCK_SIZE_K) // PF_LANES
                lpf_off = (k_start // BLOCK_SIZE_K).to(tl.int64) * (BLOCK_SIZE_N * BLOCK_SIZE_K) + tl.arange(0, PF_LANES).to(tl.int64) * lpf_piece
                lpf_sz = tl.full([PF_LANES], lpf_piece, tl.int32)
                if nt + 1 < N_TILES:
                    lpf_p = b_ptr + off_experts * stride_be + ((pid_n + 1) * BLOCK_SIZE_N).to(tl.int64) * stride_bn + lpf_off
                    tl.inline_asm_elementwise("cp.async.bulk.prefetch.L2.global [$1], $2; mov.u32 $0, 0;", "=r,l,r", [lpf_p, lpf_sz], dtype=tl.int32, is_pure=False, pack=1)
                else:
                    if pf_ok0:
                        lpf_p = pf_base0 + lpf_off
                        tl.inline_asm_elementwise("cp.async.bulk.prefetch.L2.global [$1], $2; mov.u32 $0, 0;", "=r,l,r", [lpf_p, lpf_sz], dtype=tl.int32, is_pure=False, pack=1)
"""
v2 = src.replace("def fused_moe_kernel(", "def fused_moe_kernel_v2(")
v2 = v2.replace(anchor_sig, anchor_sig + "    N_TILES: tl.constexpr = 1,\n    LPF: tl.constexpr = 0,\n    PF_LANES: tl.constexpr = 128,\n    WS: tl.constexpr = 0,\n")
a_np = "    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)\n"
assert v2.count(a_np) == 1; v2 = v2.replace(a_np, "    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N * N_TILES)\n")
v2 = v2.replace(anchor_body, anchor_body + LPF_PRE)
b0 = v2.index("    offs_bn = (pid_n * BLOCK_SIZE_N"); b1 = v2.index("    if USE_GDC and not GDC_EARLY:")
blk = "".join(("    " + l if l.strip() else l) for l in v2[b0:b1].splitlines(True))
kl = "            for k_start in range(0, K, BLOCK_SIZE_K):\n".replace("            ", "        ")
assert blk.count(kl) == 1, blk.count(kl)
blk = blk.replace(kl, kl.replace("range(0, K, BLOCK_SIZE_K)", "tl.range(0, K, BLOCK_SIZE_K, warp_specialize=WS)") + LPF_LOOP)
v2 = v2[:b0] + "    pid_nb = pid_n\n    for nt in tl.static_range(N_TILES):\n        pid_n = pid_nb * N_TILES + nt\n" + blk + v2[b1:]
modf2 = os.path.join(a.out, "x3_moe_v2kernel.py")
with open(modf2, "w") as f:
    f.write("import triton\nimport triton.language as tl\n"
            "from sglang.kernels.ops.moe.fused_moe_triton_kernels import write_zeros_to_output\n\n" + v2)
spec2 = importlib.util.spec_from_file_location("x3_moe_v2kernel", modf2); V2M = importlib.util.module_from_spec(spec2)
spec2.loader.exec_module(V2M)
isrc = inspect.getsource(K.invoke_fused_moe_kernel)
g_old = '* triton.cdiv(B.shape[1], META["BLOCK_SIZE_N"]),'
assert isrc.count(g_old) == 1
isrc = isrc.replace(g_old, '* triton.cdiv(B.shape[1], META["BLOCK_SIZE_N"] * META.get("N_TILES", 1)),').replace("def invoke_fused_moe_kernel(", "def invoke_fused_moe_kernel_v2(")
exec(compile(isrc, "invoke_v2", "exec"), K.__dict__)
INVOKE_ORIG = K.invoke_fused_moe_kernel

# ---------------------------------------------------------------- problem (same as x4_decncu.py)
E, H, I, TOP, M = 128, 2048, 768, 8, 128
g = torch.Generator(device=dev); g.manual_seed(1)
w1 = (torch.randn(E, 2 * I, H, device=dev, generator=g) * 0.05).to(torch.float8_e4m3fn)
w2 = (torch.randn(E, H, I, device=dev, generator=g) * 0.05).to(torch.float8_e4m3fn)
s1 = torch.rand(E, 2 * I // 128, H // 128, device=dev, generator=g) * 0.01
s2 = torch.rand(E, H // 128, I // 128, device=dev, generator=g) * 0.01
tk = torch.load(os.environ.get("VP_X4_TOPK", "/work/<user>/vp/pqf_846929/topk/topk_ids_layer3_idx0.pt")).to(dev)[:M].to(torch.int32)
tw = torch.full((M, TOP), 1 / TOP, device=dev)
nexp = int(torch.unique(tk).numel())
BYTES = {"up": nexp * 2 * I * H, "down": nexp * H * I}  # unique FP8 weight bytes each GEMM must read
x = torch.randn(M, H, device=dev, dtype=torch.bfloat16, generator=g)
BM = 16
sorted_ids, expert_ids, ntp = moe_align_block_size(tk, BM, E)
padded = min(M * TOP, E + 1) * (BM - 1)
TOT = M * TOP + padded
a1, a1s = sglang_per_token_group_quant_fp8(x, 128)
h2 = torch.randn(TOT, I, device=dev, dtype=torch.bfloat16, generator=g)  # down input (sorted, block-padded layout)
a2, a2s = sglang_per_token_group_quant_fp8(h2, 128)
flush = torch.empty(256 << 20, dtype=torch.uint8, device=dev)
print(f"routing: {nexp} distinct experts; unique weight bytes up {BYTES['up']/1e6:.1f} MB, down {BYTES['down']/1e6:.1f} MB; "
      f"sorted {sorted_ids.numel()} rows, total_tokens {TOT}", flush=True)

def run(gemm, cfg, out=None):
    """one launch of the GEMM kernel through SGLang's invoke_fused_moe_kernel; returns the output tensor"""
    cfg = dict(cfg); tma = cfg.pop("USE_TMA", False); pf = cfg.pop("PF", 0); nt = cfg.pop("NT", 1); lpf = cfg.pop("LPF", 0); ws = cfg.pop("WS", 0)
    v2 = nt > 1 or lpf > 0 or ws > 0
    K.fused_moe_kernel = V2M.fused_moe_kernel_v2 if v2 else (PFM.fused_moe_kernel_pf if pf else ORIG)
    invoke = K.invoke_fused_moe_kernel_v2 if v2 else INVOKE_ORIG
    if pf: cfg["PF_AHEAD"] = pf; cfg["PF_LANES"] = cfg["num_warps"] * 32
    if v2: cfg["N_TILES"] = nt; cfg["LPF"] = lpf; cfg["PF_LANES"] = cfg["num_warps"] * 32; cfg["WS"] = ws
    if gemm == "up":
        C = out if out is not None else torch.empty(TOT, 2 * I, device=dev, dtype=torch.bfloat16)
        invoke(a1, w1, None, C, a1s, s1, None, tw, tk, sorted_ids, expert_ids, ntp, False, TOP, cfg,
                                  compute_type=tl.bfloat16, use_fp8_w8a8=True, use_int8_w8a8=False, use_int8_w8a16=False,
                                  use_int4_w4a16=False, per_channel_quant=False, block_shape=[128, 128],
                                  c_sorted=True, b_use_tma=tma, filter_expert=True)
    else:
        C = out if out is not None else torch.empty(M, TOP, H, device=dev, dtype=torch.bfloat16)
        invoke(a2, w2, None, C, a2s, s2, None, tw, tk, sorted_ids, expert_ids, ntp, True, 1, cfg,
                                  compute_type=tl.bfloat16, use_fp8_w8a8=True, use_int8_w8a8=False, use_int8_w8a16=False,
                                  use_int4_w4a16=False, per_channel_quant=False, block_shape=[128, 128],
                                  a_use_tma=tma, b_use_tma=tma, filter_expert=True)
    K.fused_moe_kernel = ORIG
    return C

def timed(gemm, cfg, nsm, reps):
    s = gc_stream(nsm)
    with torch.cuda.stream(s):
        C = run(gemm, cfg); run(gemm, cfg, C); torch.cuda.synchronize()
        ts = []
        for _ in range(reps):
            flush.zero_()
            torch.cuda._sleep(3_000_000)           # ~1.5 ms: the CPU enqueues the GEMM while the GPU sleeps
            e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
            e0.record(s); run(gemm, cfg, C); e1.record(s)
            torch.cuda.synchronize(); ts.append(e0.elapsed_time(e1) * 1e3)
    return statistics.median(ts), min(ts), max(ts), C

BASE = {"up": {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 128, "GROUP_SIZE_M": 1, "num_warps": 4, "num_stages": 3, "USE_TMA": True},
        "down": {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 64, "GROUP_SIZE_M": 1, "num_warps": 4, "num_stages": 3, "USE_TMA": True}}
def cname(c):
    return (f"N{c['BLOCK_SIZE_N']}_K{c['BLOCK_SIZE_K']}_w{c['num_warps']}_s{c['num_stages']}" + ("_tma" if c.get("USE_TMA") else "")
            + (f"_pf{c['PF']}" if c.get("PF") else "") + (f"_nt{c['NT']}" if c.get("NT", 1) > 1 else "") + (f"_lpf{c['LPF']}" if c.get("LPF") else "") + (f"_ws" if c.get("WS") else ""))

if a.ncu:
    todo = json.load(open(a.ncu))
    for gemm, cfg, nsm in todo:
        s = gc_stream(nsm)
        with torch.cuda.stream(s):
            C = run(gemm, cfg); torch.cuda.synchronize()
            torch.cuda.nvtx.range_push("x3m"); torch.cuda.nvtx.range_push(f"{gemm}|{cname(cfg)}|{nsm}")
            run(gemm, cfg, C); torch.cuda.synchronize()
            torch.cuda.nvtx.range_pop(); torch.cuda.nvtx.range_pop()
    print("x3m ncu done", flush=True); sys.exit(0)

rows = []
def rec(gemm, cfg, nsm, ref, reps=a.reps):
    try:
        med, lo, hi, C = timed(gemm, cfg, nsm, reps)
    except Exception as ex:
        print(f"skip {gemm} {cname(cfg)} {nsm}: {type(ex).__name__}: {str(ex)[:120]}", flush=True); return None
    torch.cuda.synchronize()
    if ref is None: eq, rel = None, None
    else:
        eq = bool(torch.equal(C, ref))
        rel = float((C.float() - ref.float()).abs().max() / ref.float().abs().max().clamp_min(1e-30))
    gbps = BYTES[gemm] / (med * 1e-6) / 1e9
    r = dict(gemm=gemm, cfg=cname(cfg), nsm=nsm, us=med, us_min=lo, us_max=hi, gbps=gbps, pct=gbps / 4591 * 100,
             bitwise=eq, max_rel=rel, raw=cfg)
    rows.append(r)
    print(json.dumps({k: v for k, v in r.items() if k != "raw"}), flush=True)
    with open(os.path.join(a.out, "x3m.jsonl"), "a") as f: f.write(json.dumps(r) + "\n")
    return C

VALID = (sorted_ids < M * TOP)        # up output (c_sorted) rows that the kernel writes; padding rows stay garbage
def same(gemm, C, ref):
    if gemm == "up": C, ref = C[:VALID.numel()][VALID], ref[:VALID.numel()][VALID]
    return bool(torch.equal(C, ref)), float((C.float() - ref.float()).abs().max() / ref.float().abs().max().clamp_min(1e-30))
if a.ws:
    for gemm in ("up", "down"):
        ref = timed(gemm, BASE[gemm], 132, 3)[3].clone()
        cfgs = [BASE[gemm]]
        for st in (2, 3, 4, 5):
            for w in (4, 8):
                for nt in (1, 2):
                    cfgs.append(dict(BASE[gemm], WS=1, num_stages=st, num_warps=w, NT=nt))
        res = []
        for c in cfgs:
            for nsm in (40, 132, 48, 24):
                try:
                    med, lo, hi, C = timed(gemm, c, nsm, a.reps)
                except Exception as ex:
                    print(f"skip {gemm} {cname(c)} {nsm}: {type(ex).__name__}: {str(ex)[-300:]}", flush=True); break
                eq, rel = same(gemm, C, ref)
                r = dict(gemm=gemm, cfg=cname(c), nsm=nsm, us=med, us_min=lo, us_max=hi, gbps=BYTES[gemm] / (med * 1e-6) / 1e9,
                         pct=BYTES[gemm] / (med * 1e-6) / 1e9 / 4591 * 100, bitwise=eq, max_rel=rel, raw=c)
                print(json.dumps({k: v for k, v in r.items() if k != "raw"}), flush=True)
                with open(os.path.join(a.out, "x3m_ws.jsonl"), "a") as f: f.write(json.dumps(r) + "\n")
    print("x3m ws done", flush=True); sys.exit(0)

if a.v2:
    for gemm in ("up", "down"):
        ref = timed(gemm, BASE[gemm], 132, 3)[3].clone()
        cfgs = [BASE[gemm]] + [dict(BASE[gemm], NT=n) for n in (2, 4)] + [dict(BASE[gemm], LPF=p) for p in (4, 16, 64)] \
               + [dict(BASE[gemm], NT=n, LPF=p) for n in (2, 4) for p in (4, 16)] \
               + [dict(BASE[gemm], NT=2, num_stages=4), dict(BASE[gemm], NT=2, LPF=4, num_stages=4)]
        for c in cfgs:
            for nsm in (40, 132, 24, 48):
                try:
                    med, lo, hi, C = timed(gemm, c, nsm, a.reps)
                except Exception as ex:
                    print(f"skip {gemm} {cname(c)} {nsm}: {type(ex).__name__}: {str(ex)[:300]}", flush=True); break
                eq, rel = same(gemm, C, ref)
                r = dict(gemm=gemm, cfg=cname(c), nsm=nsm, us=med, us_min=lo, us_max=hi, gbps=BYTES[gemm] / (med * 1e-6) / 1e9,
                         pct=BYTES[gemm] / (med * 1e-6) / 1e9 / 4591 * 100, bitwise=eq, max_rel=rel, raw=c)
                print(json.dumps({k: v for k, v in r.items() if k != "raw"}), flush=True)
                with open(os.path.join(a.out, "x3m_v2.jsonl"), "a") as f: f.write(json.dumps(r) + "\n")
    print("x3m v2 done", flush=True); sys.exit(0)

if a.verify:
    fin = json.load(open(os.path.join(os.path.dirname(a.out.rstrip("/")), "x3m_finalists.json"))) if os.path.exists(
        os.path.join(os.path.dirname(a.out.rstrip("/")), "x3m_finalists.json")) else None
    for gemm in ("up", "down"):
        ref = timed(gemm, BASE[gemm], 132, 3)[3].clone()
        cfgs = [BASE[gemm], dict(BASE[gemm], num_stages=4), dict(BASE[gemm], PF=16), dict(BASE[gemm], PF=32),
                dict(BASE[gemm], BLOCK_SIZE_N=256), dict(BASE[gemm], BLOCK_SIZE_K=128 if gemm == "down" else 64),
                dict(BASE[gemm], BLOCK_SIZE_N=32, BLOCK_SIZE_K=64, num_stages=3)]
        for c in cfgs:
            for nsm in (24, 40, 48):
                med, lo, hi, C = timed(gemm, c, nsm, a.reps)
                eq, rel = same(gemm, C, ref)
                r = dict(gemm=gemm, cfg=cname(c), nsm=nsm, us=med, us_min=lo, us_max=hi, gbps=BYTES[gemm] / (med * 1e-6) / 1e9,
                         pct=BYTES[gemm] / (med * 1e-6) / 1e9 / 4591 * 100, bitwise=eq, max_rel=rel, raw=c)
                print(json.dumps({k: v for k, v in r.items() if k != "raw"}), flush=True)
                with open(os.path.join(a.out, "x3m_verify.jsonl"), "a") as f: f.write(json.dumps(r) + "\n")
    json.dump([[g_, c, 40] for g_ in ("up", "down") for c in (BASE[g_], dict(BASE[g_], PF=16))] + [[g_, BASE[g_], n] for g_ in ("up", "down") for n in (24, 48, 132)],
              open(os.path.join(a.out, "x3m_ncu_list.json"), "w"))
    print("x3m verify done", flush=True); sys.exit(0)

t0 = time.time()
REF = {}
for gemm in ("up", "down"):
    REF[gemm] = timed(gemm, BASE[gemm], 132, 3)[3].clone()       # numerical reference: control config, whole GPU
for gemm in ("up", "down"):
    for nsm in (24, 40, 48): rec(gemm, BASE[gemm], nsm, REF[gemm])

# (1) config sweep at 40 SM (BLOCK_M 16 = the control's; BLOCK_K <= 128 = the FP8 block size)
cands = {}
for gemm in ("up", "down"):
    res = []
    # down without TMA reads A in token order (a different layout than this harness builds) -> TMA only for down
    for tma in ((True, False) if gemm == "up" else (True,)):
        for bn in (32, 64, 128, 256):
            for bk in (64, 128):
                for w in (4, 8):
                    for st in (2, 3, 4, 6, 8):
                        if not tma and (w == 8 or st not in (3, 4)): continue
                        if bn == 32 and w == 8: continue
                        c = {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": bn, "BLOCK_SIZE_K": bk, "GROUP_SIZE_M": 1, "num_warps": w, "num_stages": st, "USE_TMA": tma}
                        out = rec(gemm, c, 40, REF[gemm], reps=9)
                        if out is not None: res.append((rows[-1]["us"], c))
    res.sort(key=lambda t: t[0]); cands[gemm] = [c for _, c in res[:3]]
    print(f"sweep {gemm} done at {time.time()-t0:.0f}s; top3 {[cname(c) for c in cands[gemm]]}", flush=True)

# (2) prefetch: control and best config, several look-aheads, at 40 SM; then the finalists at 24/40/48
fin = {}
for gemm in ("up", "down"):
    best = []
    for base in (BASE[gemm], cands[gemm][0]):
        ref_same = timed(gemm, base, 40, 3)[3].clone()          # bitwise reference: same config, no prefetch
        for pf in (16, 32, 64, 128, 256):
            c = dict(base, PF=pf); rec(gemm, c, 40, ref_same, reps=9)
            if rows and rows[-1]["cfg"] == cname(c): best.append((rows[-1]["us"], c))
    best.sort(key=lambda t: t[0])
    fin[gemm] = [BASE[gemm]] + cands[gemm][:3] + [c for _, c in best[:2]]
for gemm in ("up", "down"):
    for c in fin[gemm]:
        for nsm in (24, 40, 48):
            rec(gemm, c, nsm, REF[gemm])
json.dump({g: [dict(c) for c in fin[g]] for g in fin}, open(os.path.join(a.out, "x3m_finalists.json"), "w"))
ncu_list = [[g_, c, n] for g_ in fin for c in fin[g_] for n in (24, 40, 48)]
json.dump(ncu_list, open(os.path.join(a.out, "x3m_ncu_list.json"), "w"))
print(f"x3m done {time.time()-t0:.0f}s", flush=True)
