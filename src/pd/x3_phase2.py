"""x3_phase2.py (= x3_phase.py with decode batch size / context from X3P_BS / X3P_CTX, default 128 / 1536)
x3_phase.py -- how much do decode and prefill leave for each other? One Qwen3-30B-A3B layer's main kernels per phase,
standalone (no model load), each phase on its own green context (decode 48 SM, prefill 84 SM), eager.
  decode  (bs=128, ctx 1536): qkv GEMM [128x2048]x[2048x5120], FA3 decode (flash_attn_with_kvcache, page_size 1,
          scattered pages), o GEMM [128x4096]x[4096x2048], fused_moe M=128 (real topk dump, tuned config if
          VP_X3_MOECFG is given). GEMMs are bf16 torch.matmul -- an approximation of the FP8 block GEMMs.
  prefill (chunk 2048, causal, fresh sequence): qkv GEMM [2048x2048]x[2048x5120], FA3 varlen causal 2048,
          o GEMM [2048x4096]x[4096x2048], fused_moe M=2048 (uniform random top-8 routing, SGLang default config).
modes:
  --ncu : each kernel group once inside NVTX "x3p/<phase>|<nsm>" (for ncu --nvtx-include "x3p/")
  default: sustained loops (>= SECS s each) for decode@48, prefill@84, both concurrently, decode@132, prefill@132,
          with nvidia-smi sampled every 100 ms -> per-iteration time (CUDA events) and mean power / SM clock.
"""
import ctypes, json, os, statistics, subprocess, sys, time, threading
import torch
from torch.cuda.streams import ExternalStream

dev = torch.device("cuda")
lib = ctypes.CDLL(os.environ.get("VP_GC_LIB", "vp_gc.so"))
NSM = torch.cuda.get_device_properties(0).multi_processor_count

def gc_pair(ga, gb):
    A = (ctypes.c_int * len(ga))(*ga); B = (ctypes.c_int * len(gb))(*gb)
    out = (ctypes.c_ulonglong * 2)(); sms = (ctypes.c_int * 2)()
    rc = lib.vp_gc_streams(A, len(ga), B, len(gb), out, sms)
    return rc, out, sms
# decode = groups 0..5 (48 SM); prefill = the other groups + the remainder (84 SM). Number of groups differs per node.
if os.environ.get("X3P_DEC_G") and os.environ.get("X3P_PRE_G"):
    # explicit 8-SM group lists (id == number of groups is the remainder), e.g. decode "0,1,2,3,4" / prefill "5,...,14,15"
    # a trailing "R" in X3P_PRE_G ("5,R") means: every group from the last listed id up to and including the remainder
    # (the group count differs per node, 15..17, so try each)
    _pg = os.environ["X3P_PRE_G"].split(","); _dg = [int(x) for x in os.environ["X3P_DEC_G"].split(",")]
    if _pg[-1] == "R":
        for ng in (16, 15, 17):
            rc, out, sms = gc_pair(list(range(int(_pg[-2]), ng + 1)), _dg)
            if rc == 0: break
    else:
        rc, out, sms = gc_pair([int(x) for x in _pg], _dg); ng = -1
else:
    for ng in (16, 15, 17):
        rc, out, sms = gc_pair(list(range(6, ng + 1)), list(range(6)))
        if rc == 0: break
assert rc == 0, rc
S_PRE = ExternalStream(stream_ptr=out[0], device=dev); S_DEC = ExternalStream(stream_ptr=out[1], device=dev)
N_PRE, N_DEC = int(sms[0]), int(sms[1])
S_FULL = torch.cuda.Stream()
print(f"green contexts: prefill {N_PRE} SM, decode {N_DEC} SM (groups {ng})", flush=True)

from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
set_global_server_args_for_scheduler(ServerArgs(model_path=os.environ.get("X2_MODEL", "/work/<user>/models/Qwen3-30B-A3B-Instruct-2507-FP8")))
from sglang.srt.layers.moe.moe_runner import MoeRunnerConfig
from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import fused_moe
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.layers.moe.moe_runner.triton_utils import override_config
from sgl_kernel.flash_attn import flash_attn_with_kvcache, flash_attn_varlen_func

E, H, I, TOP = 128, 2048, 768, 8
w1 = (torch.randn(E, 2 * I, H, device=dev) * 0.05).to(torch.float8_e4m3fn)
w2 = (torch.randn(E, H, I, device=dev) * 0.05).to(torch.float8_e4m3fn)
s1 = torch.rand(E, 2 * I // 128, H // 128, device=dev) * 0.01
s2 = torch.rand(E, H // 128, I // 128, device=dev) * 0.01
cfg = MoeRunnerConfig(inplace=True)
DBS = int(os.environ.get("X3P_BS", "128"))
tkd = torch.load(os.environ.get("VP_X4_TOPK", "/work/<user>/vp/pqf_846929/topk/topk_ids_layer3_idx0.pt")).to(dev)[:DBS].to(torch.int32)
rd = StandardTopKOutput(topk_weights=torch.full((DBS, TOP), 1 / TOP, device=dev), topk_ids=tkd, router_logits=torch.zeros(DBS, E, device=dev))
g = torch.Generator(device=dev); g.manual_seed(5)
tkp = torch.stack([torch.randperm(E, device=dev, generator=g)[:TOP] for _ in range(2048)]).to(torch.int32)
rp = StandardTopKOutput(topk_weights=torch.full((2048, TOP), 1 / TOP, device=dev), topk_ids=tkp, router_logits=torch.zeros(2048, E, device=dev))
mcfg = json.load(open(os.environ["VP_X3_MOECFG"])) if os.environ.get("VP_X3_MOECFG") else None
xd0 = torch.randn(DBS, H, device=dev, dtype=torch.bfloat16); xd = xd0.clone()
xp0 = torch.randn(2048, H, device=dev, dtype=torch.bfloat16); xp = xp0.clone()
def moe_dec():
    xd.copy_(xd0)
    if mcfg:
        with override_config(mcfg["up"]):
            fused_moe(xd, w1, w2, rd, moe_runner_config=cfg, use_fp8_w8a8=True, w1_scale=s1, w2_scale=s2, block_shape=[128, 128])
    else:
        fused_moe(xd, w1, w2, rd, moe_runner_config=cfg, use_fp8_w8a8=True, w1_scale=s1, w2_scale=s2, block_shape=[128, 128])
def moe_pre():
    xp.copy_(xp0)
    fused_moe(xp, w1, w2, rp, moe_runner_config=cfg, use_fp8_w8a8=True, w1_scale=s1, w2_scale=s2, block_shape=[128, 128])

BS, CTX, HQ, HK, D = DBS, int(os.environ.get("X3P_CTX", "1536")), 32, 4, 128
kc = torch.randn(BS * CTX + 8, 1, HK, D, device=dev, dtype=torch.bfloat16); vc = torch.randn_like(kc)
pt = torch.randperm(BS * CTX, device=dev).to(torch.int32).view(BS, CTX)
qd = torch.randn(BS, 1, HQ, D, device=dev, dtype=torch.bfloat16)
sl = torch.full((BS,), CTX, device=dev, dtype=torch.int32)
def fa3_dec():
    flash_attn_with_kvcache(q=qd, k_cache=kc, v_cache=vc, page_table=pt, cache_seqlens=sl, max_seqlen_q=1,
                            softmax_scale=D ** -0.5, causal=True)
NP = 2048
qp = torch.randn(NP, HQ, D, device=dev, dtype=torch.bfloat16)
kp = torch.randn(NP, HK, D, device=dev, dtype=torch.bfloat16); vp = torch.randn_like(kp)
cu = torch.tensor([0, NP], device=dev, dtype=torch.int32)
def fa3_pre():
    flash_attn_varlen_func(qp, kp, vp, cu, cu, max_seqlen_q=NP, max_seqlen_k=NP, softmax_scale=D ** -0.5, causal=True)
Wqkv = torch.randn(H, 5120, device=dev, dtype=torch.bfloat16) * 0.02; Wo = torch.randn(4096, H, device=dev, dtype=torch.bfloat16) * 0.02
ad = torch.randn(DBS, H, device=dev, dtype=torch.bfloat16); bd = torch.randn(DBS, 4096, device=dev, dtype=torch.bfloat16)
ap = torch.randn(NP, H, device=dev, dtype=torch.bfloat16); bp = torch.randn(NP, 4096, device=dev, dtype=torch.bfloat16)
dec_parts = [("qkv", lambda: ad @ Wqkv), ("attn", fa3_dec), ("o", lambda: bd @ Wo), ("moe", moe_dec)]
pre_parts = [("qkv", lambda: ap @ Wqkv), ("attn", fa3_pre), ("o", lambda: bp @ Wo), ("moe", moe_pre)]
def layer(parts):
    for _, f in parts: f()

if "--ncu" in sys.argv:
    for phase, parts, s, n in (("dec", dec_parts, S_DEC, N_DEC), ("pre", pre_parts, S_PRE, N_PRE), ("dec", dec_parts, S_FULL, NSM), ("pre", pre_parts, S_FULL, NSM)):
        with torch.cuda.stream(s):
            layer(parts); torch.cuda.synchronize()
            for name, f in parts:
                torch.cuda.nvtx.range_push("x3p"); torch.cuda.nvtx.range_push(f"{phase}_{name}|{n}")
                f(); torch.cuda.synchronize()
                torch.cuda.nvtx.range_pop(); torch.cuda.nvtx.range_pop()
    print("x3p ncu done", flush=True); sys.exit(0)

SECS = float(os.environ.get("X3P_SECS", "12"))
def sampler(stop, rows):
    p = subprocess.Popen(["nvidia-smi", "-i", os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0], "--query-gpu=power.draw,clocks.sm,clocks_event_reasons.active",
                          "--format=csv,noheader,nounits", "-lms", "100"], stdout=subprocess.PIPE, text=True)
    for line in p.stdout:
        rows.append((time.time(), line.strip()))
        if stop.is_set(): break
    p.terminate()

def run(label, jobs):
    """jobs: list of (parts, stream). One CPU thread per stream repeats its layer in batches of 20 for SECS seconds,
    throttled on its own events (<= 3 batches queued); power is averaged only while every stream is still enqueueing."""
    for parts, s in jobs:
        with torch.cuda.stream(s): layer(parts)
    torch.cuda.synchronize()
    stop = threading.Event(); rows = []
    th = threading.Thread(target=sampler, args=(stop, rows), daemon=True); th.start(); time.sleep(0.5)
    t0 = time.time(); ev = [[] for _ in jobs]; t_end = [0.0] * len(jobs)
    def worker(i, parts, s):
        while time.time() - t0 < SECS:
            a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
            with torch.cuda.stream(s):
                a.record(s)
                for _ in range(20): layer(parts)
                b.record(s)
            ev[i].append((a, b))
            if len(ev[i]) > 3: ev[i][-3][1].synchronize()
        t_end[i] = time.time()
    ws = [threading.Thread(target=worker, args=(i, p, s)) for i, (p, s) in enumerate(jobs)]
    [w.start() for w in ws]; [w.join() for w in ws]
    t1 = min(t_end); torch.cuda.synchronize(); stop.set(); th.join(timeout=3)
    w = [r for (t, r) in rows if t0 + 1 <= t <= t1]
    pw = [float(r.split(",")[0]) for r in w if r]; ck = [float(r.split(",")[1]) for r in w if r]
    rs = sorted({r.split(",")[2].strip() for r in w if r})
    per = [statistics.median([x.elapsed_time(y) / 20 for x, y in e[1:]]) for e in ev]
    print(f"phase,{label},layer_ms={'/'.join(f'{p:.3f}' for p in per)},batches={'/'.join(str(len(e)) for e in ev)},power_W_mean={statistics.mean(pw):.0f},power_W_max={max(pw):.0f},"
          f"sm_MHz_median={statistics.median(ck):.0f},samples={len(pw)},reasons={'|'.join(rs)}", flush=True)

run(f"decode@{N_DEC}", [(dec_parts, S_DEC)])
run(f"prefill@{N_PRE}", [(pre_parts, S_PRE)])
run(f"both decode@{N_DEC}+prefill@{N_PRE}", [(dec_parts, S_DEC), (pre_parts, S_PRE)])
run(f"decode@{NSM}", [(dec_parts, S_FULL)])
run(f"prefill@{NSM}", [(pre_parts, S_FULL)])
print("x3p done", flush=True)
