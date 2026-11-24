"""x3_moe_alt.py -- X3 (cont. 3): off-the-shelf decode-MoE backends vs the tuned SGLang Triton fused_moe, whole MoE
layer (routing given -> output), Qwen3-30B-A3B shape, bs=128 tokens, top-8 of 128 experts (real topk dump, 112
distinct), FP8 block-128 weights (random), bf16 activations; inside 40 / 48 SM green contexts and the whole GPU.
Every backend includes its own pre/post processing (align / permute / quant / activation / combine), and DeepGEMM is
also timed per stage (pre_permute | GEMM+act+GEMM | post_permute).
  triton     sglang fused_moe, config dir = moecfg_gc6b_dec (SGLANG_MOE_CONFIG_DIR)   [control]
  dg_masked  SGLang DeepGEMM runner, standard dispatch -> masked layout (fp8_m_grouped_gemm_nt_masked),
             deep_gemm.set_num_sms(partition size)
  dg_compact same runner, compact/contiguous layout (m_grouped_fp8_gemm_nt_contiguous)
  cutlass    sglang cutlass_fused_experts_fp8 (sgl_kernel fp8_blockwise_scaled_grouped_mm)
  fi_cutlass flashinfer cutlass_fused_moe(use_deepseek_fp8_block_scale=True) (SM90-only path)
Numerics vs the triton output on the whole GPU (max |diff| / max |ref|). Effective % = 528.5 MB weights / t / 4,591.
usage: python x3_moe_alt.py --out DIR [--ncu "name|nsm,..."]
"""
import argparse, ctypes, json, os, statistics, sys, traceback
import torch
from torch.cuda.streams import ExternalStream
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--reps", type=int, default=15)
ap.add_argument("--ncu", default="")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
dev = torch.device("cuda"); NSM = torch.cuda.get_device_properties(0).multi_processor_count
lib = ctypes.CDLL(os.environ.get("VP_GC_LIB", "vp_gc.so")); STREAMS = {}
def gc_stream(nsm):
    if nsm in STREAMS: return STREAMS[nsm]
    if nsm >= NSM: STREAMS[nsm] = torch.cuda.Stream(); return STREAMS[nsm]
    k = nsm // 8
    for ng in (15, 16, 17):
        gd = list(range(k)); gp = list(range(k, ng + 1))
        A = (ctypes.c_int * len(gp))(*gp); B = (ctypes.c_int * len(gd))(*gd)
        out = (ctypes.c_ulonglong * 2)(); sms = (ctypes.c_int * 2)()
        if lib.vp_gc_streams(A, len(gp), B, len(gd), out, sms) == 0: break
    STREAMS[nsm] = ExternalStream(stream_ptr=out[1], device=dev); return STREAMS[nsm]

from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
set_global_server_args_for_scheduler(ServerArgs(model_path=os.environ.get("X2_MODEL", "/work/<user>/models/Qwen3-30B-A3B-Instruct-2507-FP8")))
from sglang.srt.distributed import init_distributed_environment, initialize_model_parallel
init_distributed_environment(world_size=1, rank=0, local_rank=0, distributed_init_method=f"tcp://127.0.0.1:{29500 + os.getpid() % 1000}", backend="nccl")
initialize_model_parallel(1)   # 1-rank TP group: the out-of-place fused_moe path asks for it (symmetric-memory check)
from sglang.srt.layers.moe.moe_runner import MoeRunnerConfig
from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import fused_moe
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatchOutput

E, H, I, TOP, M = 128, 2048, 768, 8, 128
g = torch.Generator(device=dev); g.manual_seed(1)
w1 = (torch.randn(E, 2 * I, H, device=dev, generator=g) * 0.05).to(torch.float8_e4m3fn)
w2 = (torch.randn(E, H, I, device=dev, generator=g) * 0.05).to(torch.float8_e4m3fn)
s1 = torch.rand(E, 2 * I // 128, H // 128, device=dev, generator=g) * 0.01
s2 = torch.rand(E, H // 128, I // 128, device=dev, generator=g) * 0.01
tk = torch.load(os.environ.get("VP_X4_TOPK", "/work/<user>/vp/pqf_846929/topk/topk_ids_layer3_idx0.pt")).to(dev)[:M].to(torch.int32)
tw = torch.rand(M, TOP, device=dev, generator=g); tw = tw / tw.sum(-1, keepdim=True)
topk = StandardTopKOutput(topk_weights=tw, topk_ids=tk, router_logits=torch.zeros(M, E, device=dev))
x = torch.randn(M, H, device=dev, dtype=torch.bfloat16, generator=g)
nexp = int(torch.unique(tk).numel()); WB = nexp * (2 * I * H + H * I)
flush = torch.empty(256 << 20, dtype=torch.uint8, device=dev)
RC = MoeRunnerConfig(num_experts=E, num_local_experts=E, hidden_size=H, intermediate_size_per_partition=I, top_k=TOP,
                     params_dtype=torch.bfloat16, inplace=False)

def mk_triton(nsm):
    return lambda: fused_moe(x, w1, w2, topk, moe_runner_config=RC, use_fp8_w8a8=True, w1_scale=s1, w2_scale=s2, block_shape=[128, 128])

def mk_dg(nsm, layout):
    import deep_gemm
    from sglang.srt.layers.moe.moe_runner.deep_gemm import (DeepGemmMoeQuantInfo, DeepGemmRunnerCore,
        pre_permute_standard_to_deep_gemm, post_permute_deep_gemm_to_standard)
    qi = DeepGemmMoeQuantInfo(w13_weight=w1, w2_weight=w2, use_fp8=True, w13_scale=s1, w2_scale=s2, block_shape=[128, 128])
    core = DeepGemmRunnerCore(RC)
    def stages():
        os.environ["SGLANG_DEEPGEMM_STANDARD_LAYOUT"] = layout
        deep_gemm.set_num_sms(min(nsm, NSM))
        st = {}
        inp = pre_permute_standard_to_deep_gemm(StandardDispatchOutput(x, None, topk), qi, RC, st)
        return inp, st
    def f():
        inp, st = stages()
        out = core.run(inp, qi, st)
        return post_permute_deep_gemm_to_standard(out, qi, RC, st).hidden_states
    f.parts = (stages, core, qi)
    return f

CUT = {}
def mk_cutlass(nsm):
    from sglang.srt.layers.moe.cutlass_moe import cutlass_fused_experts_fp8
    if not CUT:
        i64 = dict(device=dev, dtype=torch.int64)
        CUT.update(ab1=torch.full((E,), H, **i64), c1=torch.full((E,), 2 * I, **i64), ab2=torch.full((E,), I, **i64),
                   c2=torch.full((E,), H, **i64), ws=torch.empty(90000, device=dev, dtype=torch.uint8),
                   ap=torch.empty(E, **i64), bp=torch.empty(E, **i64), op=torch.empty(E, **i64), asp=torch.empty(E, **i64),
                   bsp=torch.empty(E, **i64), eo=torch.empty(E + 1, device=dev, dtype=torch.int32),
                   p1=torch.empty(E, 3, device=dev, dtype=torch.int32), p2=torch.empty(E, 3, device=dev, dtype=torch.int32))
    c = CUT
    return lambda: cutlass_fused_experts_fp8(x, w1.transpose(1, 2), w2.transpose(1, 2), s1.transpose(1, 2), s2.transpose(1, 2),
                                             tw, tk, c["ab1"], c["c1"], c["ab2"], c["c2"], c["ws"], c["ap"], c["bp"], c["op"],
                                             c["asp"], c["bsp"], c["eo"], c["p1"], c["p2"], use_fp8_blockscale=True)

def mk_fi(nsm, swap):
    from flashinfer.fused_moe import cutlass_fused_moe
    w1f = torch.cat([w1[:, I:], w1[:, :I]], 1).contiguous() if swap else w1
    s1f = torch.cat([s1[:, I // 128:], s1[:, :I // 128]], 1).contiguous() if swap else s1
    out = torch.empty(M, H, device=dev, dtype=torch.bfloat16)
    def f():
        r = cutlass_fused_moe(x, tk, tw, w1f, w2, torch.bfloat16, quant_scales=[s1f.contiguous(), s2.contiguous()],
                              use_deepseek_fp8_block_scale=True, output=out)
        return r[0] if isinstance(r, (list, tuple)) else r
    return f

def make(name, nsm):
    if name == "triton": return mk_triton(nsm)
    if name == "dg_masked": return mk_dg(nsm, "masked")
    if name == "dg_compact": return mk_dg(nsm, "compact")
    if name == "cutlass": return mk_cutlass(nsm)
    if name == "fi_cutlass": return mk_fi(nsm, False)
    if name == "fi_cutlass_swap": return mk_fi(nsm, True)

def timed(fn, nsm, reps):
    s = gc_stream(nsm)
    with torch.cuda.stream(s):
        o = fn(); fn(); torch.cuda.synchronize(); ts = []
        for _ in range(reps):
            flush.zero_(); torch.cuda._sleep(3_000_000)
            e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
            e0.record(s); o = fn(); e1.record(s); torch.cuda.synchronize(); ts.append(e0.elapsed_time(e1) * 1e3)
    return statistics.median(ts), min(ts), max(ts), o

def dg_stage_times(fn, nsm, reps):
    stages, core, qi = fn.parts
    from sglang.srt.layers.moe.moe_runner.deep_gemm import post_permute_deep_gemm_to_standard
    s = gc_stream(nsm); out = {"pre": [], "gemm": [], "post": []}
    with torch.cuda.stream(s):
        for _ in range(reps):
            flush.zero_(); torch.cuda._sleep(3_000_000)
            ev = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
            ev[0].record(s); inp, st = stages(); ev[1].record(s); o = core.run(inp, qi, st); ev[2].record(s)
            post_permute_deep_gemm_to_standard(o, qi, RC, st); ev[3].record(s); torch.cuda.synchronize()
            for k, (i, j) in zip(("pre", "gemm", "post"), ((0, 1), (1, 2), (2, 3))): out[k].append(ev[i].elapsed_time(ev[j]) * 1e3)
    return {k: statistics.median(v) for k, v in out.items()}

ref = timed(mk_triton(NSM), NSM, 3)[3].float().clone()
if a.ncu:
    for item in a.ncu.split(","):
        name, nsm = item.split("|"); nsm = int(nsm); fn = make(name, nsm); s = gc_stream(nsm)
        with torch.cuda.stream(s):
            fn(); torch.cuda.synchronize()
            torch.cuda.nvtx.range_push("x3b"); torch.cuda.nvtx.range_push(f"{name}|{nsm}")
            fn(); torch.cuda.synchronize(); torch.cuda.nvtx.range_pop(); torch.cuda.nvtx.range_pop()
    print("x3b ncu done", flush=True); sys.exit(0)
for name in (os.environ["X3B_ONLY"].split(",") if os.environ.get("X3B_ONLY") else ("triton", "dg_masked", "dg_compact", "cutlass", "fi_cutlass", "fi_cutlass_swap")):
    for nsm in (40, 48, 132):
        try:
            fn = make(name, nsm)
            med, lo, hi, o = timed(fn, nsm, a.reps)
            o = o.float(); rel = float((o - ref).abs().max() / ref.abs().max())
            r = dict(name=name, nsm=nsm, us=med, us_min=lo, us_max=hi, pct=WB / med / 1e3 / 4591 * 100,
                     bitwise=bool(torch.equal(o, ref)), max_rel=rel, nan=bool(torch.isnan(o).any()))
            if name.startswith("dg_"): r["stages_us"] = dg_stage_times(fn, nsm, a.reps)
        except Exception as ex:
            r = dict(name=name, nsm=nsm, error=f"{type(ex).__name__}: {str(ex)[:300]}")
            traceback.print_exc()
        print(json.dumps(r), flush=True)
        with open(os.path.join(a.out, "x3b.jsonl"), "a") as f: f.write(json.dumps(r) + "\n")
print("x3b done", flush=True)
