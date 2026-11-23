"""x4_decncu.py -- decode kernels of Qwen3-30B-A3B on SM-limited green contexts, standalone (no model load), for ncu.
  fused_moe: M=128 tokens, routing = first 128 rows of a real topk dump (pqf_846929, layer 3), random FP8 weights,
             config = SGLang's (installed table / fallback) unless VP_X4_MOECFG=<json file with {"up":..,"down":..}>
  FA3 decode: flash_attn_with_kvcache, bs=128, ctx 1536, 32 q / 4 kv heads, d=128, page_size 1, bf16 KV
Each kernel group runs warm-up then once inside NVTX "x4/<what>|<nsm>" (ncu --nvtx-include x4/). Without ncu it also
prints CUDA-event times (median of 20).
"""
import ctypes, json, os, statistics, sys
import torch
from torch.cuda.streams import ExternalStream

dev = torch.device("cuda")
lib = ctypes.CDLL(os.environ.get("VP_GC_LIB", "vp_gc.so"))
NSM = torch.cuda.get_device_properties(0).multi_processor_count
streams = {NSM: torch.cuda.Stream()}
for k in (6, 8):
    gd = list(range(k)); gp = [g for g in range(16) if g not in gd]
    A = (ctypes.c_int * len(gp))(*gp); B = (ctypes.c_int * len(gd))(*gd)
    out = (ctypes.c_ulonglong * 2)(); sms = (ctypes.c_int * 2)()
    assert lib.vp_gc_streams(A, len(gp), B, len(gd), out, sms) == 0
    streams[int(sms[1])] = ExternalStream(stream_ptr=out[1], device=dev)

from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
set_global_server_args_for_scheduler(ServerArgs(model_path=os.environ.get("X2_MODEL", "/work/<user>/models/Qwen3-30B-A3B-Instruct-2507-FP8")))
from sglang.srt.layers.moe.moe_runner import MoeRunnerConfig
from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import fused_moe
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.layers.moe.moe_runner.triton_utils import override_config
from sgl_kernel.flash_attn import flash_attn_with_kvcache

E, H, I, TOP = 128, 2048, 768, 8
w1 = (torch.randn(E, 2 * I, H, device=dev) * 0.05).to(torch.float8_e4m3fn)
w2 = (torch.randn(E, H, I, device=dev) * 0.05).to(torch.float8_e4m3fn)
s1 = torch.rand(E, 2 * I // 128, H // 128, device=dev) * 0.01
s2 = torch.rand(E, H // 128, I // 128, device=dev) * 0.01
tk = torch.load(os.environ.get("VP_X4_TOPK", "/work/<user>/vp/pqf_846929/topk/topk_ids_layer3_idx0.pt")).to(dev)[:128].to(torch.int32)
r = StandardTopKOutput(topk_weights=torch.full((128, TOP), 1 / TOP, device=dev), topk_ids=tk, router_logits=torch.zeros(128, E, device=dev))
print(f"MoE routing: {int(torch.unique(tk).numel())} distinct experts in 128 tokens", flush=True)
x0 = torch.randn(128, H, device=dev, dtype=torch.bfloat16); x = x0.clone()
cfg = MoeRunnerConfig(inplace=True)
mcfg = json.load(open(os.environ["VP_X4_MOECFG"])) if os.environ.get("VP_X4_MOECFG") else None
def moe():
    x.copy_(x0)
    if mcfg:
        with override_config(mcfg["up"]):
            fused_moe(x, w1, w2, r, moe_runner_config=cfg, use_fp8_w8a8=True, w1_scale=s1, w2_scale=s2, block_shape=[128, 128])
    else:
        fused_moe(x, w1, w2, r, moe_runner_config=cfg, use_fp8_w8a8=True, w1_scale=s1, w2_scale=s2, block_shape=[128, 128])

BS, CTX, HQ, HK, D = 128, 1536, 32, 4, 128
kc = torch.randn(BS * CTX + 8, 1, HK, D, device=dev, dtype=torch.bfloat16); vc = torch.randn_like(kc)
pt = torch.randperm(BS * CTX, device=dev).to(torch.int32).view(BS, CTX)   # scattered pages, like a real KV pool
q = torch.randn(BS, 1, HQ, D, device=dev, dtype=torch.bfloat16)
sl = torch.full((BS,), CTX, device=dev, dtype=torch.int32)
nsplit = int(os.environ.get("VP_X4_SPLITS", "0"))
def fa3():
    flash_attn_with_kvcache(q=q, k_cache=kc, v_cache=vc, page_table=pt, cache_seqlens=sl, max_seqlen_q=1,
                            softmax_scale=D ** -0.5, causal=True, num_splits=nsplit)

def timed(fn, s, n=20):
    ts = []
    with torch.cuda.stream(s):
        for _ in range(3): fn()
        torch.cuda.synchronize()
        for _ in range(n):
            e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
            e0.record(s); fn(); e1.record(s); torch.cuda.synchronize(); ts.append(e0.elapsed_time(e1) * 1e3)
    return statistics.median(ts)

def labelled(name, fn, s):
    with torch.cuda.stream(s):
        fn(); torch.cuda.synchronize()
        torch.cuda.nvtx.range_push("x4"); torch.cuda.nvtx.range_push(name)
        fn(); torch.cuda.synchronize()
        torch.cuda.nvtx.range_pop(); torch.cuda.nvtx.range_pop()

ncu = os.environ.get("VP_X4_NCU") == "1"
for nsm, s in sorted(streams.items()):
    for name, fn in (("moe", moe), ("fa3dec", fa3)):
        lab = f"{name}|{nsm}"
        if ncu:
            labelled(lab, fn, s)
        else:
            print(f"{lab}: {timed(fn, s):.1f} us", flush=True)
print("x4 done", flush=True)
