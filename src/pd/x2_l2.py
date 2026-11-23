"""x2_l2.py -- X2: does a second fused_moe kernel that reuses experts just read by a first one hit in L2?

Qwen3-30B-A3B MoE shape (E=128, hidden 2048, intermediate 768, FP8 block 128x128, top-8), random FP8 weights.
kernel 1 = decode rows: 128 tokens, top-8 over E_dec = experts 0..97 (98 experts, like the measured bs=128 decode).
kernel 2 = prefill rows: P tokens routed only to a subset S of E_dec (|S| = 1, 4, 8, 16; each expert 4.72 MB),
           S taken from the end of E_dec ('last', most recently streamed by kernel 1) or the start ('first').
cases: cold          L2 flushed, kernel 2 alone
       repeat_k2     L2 flushed, kernel 2, kernel 2 again (positive control for the L2-reuse measurement)
       after_dec     L2 flushed, kernel 1, kernel 2
       after_gemm    L2 flushed, kernel 1, a bf16 GEMM [2048x4096]x[4096x2048] (prefill-GEMM interference), kernel 2
       after_stream  L2 flushed, kernel 1, a 256 MB device copy (prefill-attention-like streaming), kernel 2
Kernel 2 runs inside NVTX range 'k2' with an inner range '<case>|<pos>|<k>'; under ncu (cache-control none) the
fused_moe kernels give dram__bytes_read and lts__t_sector_hit_rate. Without ncu, CUDA-event times are recorded.
usage: python x2_l2.py --out DIR [--P 512] [--reps 20]
"""
import argparse, json, os, statistics, sys
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--P", type=int, default=512)
ap.add_argument("--reps", type=int, default=20)
ap.add_argument("--ncu", action="store_true", help="one pass per case, no timing loop")
ap.add_argument("--prof", action="store_true", help="kernel durations of kernel 2's fused_moe GEMMs via torch.profiler (no L2 interference)")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
set_global_server_args_for_scheduler(ServerArgs(model_path=os.environ.get("X2_MODEL", "/work/<user>/models/Qwen3-30B-A3B-Instruct-2507-FP8")))
from sglang.srt.layers.moe.moe_runner import MoeRunnerConfig
from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import fused_moe
from sglang.srt.layers.moe.topk import StandardTopKOutput

torch.manual_seed(0)
dev = "cuda"
E, H, I, TOP = 128, 2048, 768, 8
w1 = (torch.randn(E, 2 * I, H, device=dev) * 0.05).to(torch.float8_e4m3fn)
w2 = (torch.randn(E, H, I, device=dev) * 0.05).to(torch.float8_e4m3fn)
s1 = torch.rand(E, (2 * I) // 128, H // 128, device=dev, dtype=torch.float32) * 0.01
s2 = torch.rand(E, H // 128, I // 128, device=dev, dtype=torch.float32) * 0.01
cfg = MoeRunnerConfig(inplace=True)  # same as the SGLang tuner; non-inplace path needs a TP group
EDEC = list(range(98))


def route(n, experts, g):
    ex = torch.tensor(experts, device=dev)
    if len(experts) >= TOP:
        idx = torch.stack([torch.randperm(len(experts), generator=g, device="cpu")[:TOP] for _ in range(n)]).to(dev)
    else:
        idx = torch.randint(0, len(experts), (n, TOP), generator=g).to(dev)
    ids = ex[idx].to(torch.int32)
    w = torch.full((n, TOP), 1.0 / TOP, device=dev)
    return StandardTopKOutput(topk_weights=w, topk_ids=ids, router_logits=torch.zeros(n, E, device=dev))


g = torch.Generator().manual_seed(1)
x_dec0 = torch.randn(128, H, device=dev, dtype=torch.bfloat16); x_dec = x_dec0.clone()
r_dec = route(128, EDEC, g)
x_pre0 = torch.randn(a.P, H, device=dev, dtype=torch.bfloat16); x_pre = x_pre0.clone()
flush_buf = torch.empty(256 << 20, dtype=torch.uint8, device=dev)
ga = torch.randn(2048, 4096, device=dev, dtype=torch.bfloat16); gb = torch.randn(4096, 2048, device=dev, dtype=torch.bfloat16)
cp_src = torch.empty(256 << 20, dtype=torch.uint8, device=dev); cp_dst = torch.empty_like(cp_src)


def moe(x, r):
    return fused_moe(x, w1, w2, r, moe_runner_config=cfg, use_fp8_w8a8=True, w1_scale=s1, w2_scale=s2,
                     block_shape=[128, 128])


def flush():
    flush_buf.fill_(1)  # 256 MB write evicts L2 (50 MB)


def run_case(case, r_pre, label, timed):
    x_dec.copy_(x_dec0); x_pre.copy_(x_pre0)  # inplace MoE overwrites its input; restore (4.5 MB, before the flush)
    flush()
    if case != "cold":
        moe(x_dec, r_dec)
    if case == "after_gemm":
        torch.matmul(ga, gb)
    elif case == "after_stream":
        cp_dst.copy_(cp_src)
    elif case == "repeat_k2":  # positive control: the same kernel 2 just ran, so its experts should be L2-resident
        moe(x_pre, r_pre)
    ev = None
    if timed:
        torch.cuda._sleep(int(3e6))  # queue-ahead (~1.5 ms): kernel 2 fully enqueued before the GPU reaches it
    if timed:
        e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True); e0.record()
    torch.cuda.nvtx.range_push("k2"); torch.cuda.nvtx.range_push(label)
    moe(x_pre, r_pre)
    torch.cuda.nvtx.range_pop(); torch.cuda.nvtx.range_pop()
    if timed:
        e1.record(); torch.cuda.synchronize(); ev = e0.elapsed_time(e1)
    return ev


# warmup / JIT for both token counts
for _ in range(3):
    x_dec.copy_(x_dec0); x_pre.copy_(x_pre0); moe(x_dec, r_dec); moe(x_pre, route(a.P, EDEC[-8:], g))
torch.cuda.synchronize()
res = []
for k in ((1, 4, 8, 16) if not a.prof else ()):
    for pos in ("last", "first"):
        S = EDEC[-k:] if pos == "last" else EDEC[:k]
        r_pre = route(a.P, S, torch.Generator().manual_seed(100 + k))
        for case in ("cold", "after_dec", "after_gemm", "after_stream", "repeat_k2"):
            label = f"{case}|{pos}|{k}"
            if a.ncu:
                run_case(case, r_pre, label, False)
            else:
                ts = [run_case(case, r_pre, label, True) for _ in range(a.reps)]
                res.append(dict(case=case, pos=pos, k=k, P=a.P, ms_med=statistics.median(ts), ms_min=min(ts), ms_max=max(ts)))
                print(f"{label}: kernel-2 fused_moe {statistics.median(ts)*1e3:.1f} us [{min(ts)*1e3:.1f}-{max(ts)*1e3:.1f}]", flush=True)
torch.cuda.synchronize()
if a.prof:
    from torch.profiler import profile, ProfilerActivity
    out = []
    for k in (1, 4, 8, 16):
        for pos in ("last", "first"):
            S = EDEC[-k:] if pos == "last" else EDEC[:k]
            r_pre = route(a.P, S, torch.Generator().manual_seed(100 + k))
            for case in ("cold", "after_dec", "after_gemm", "after_stream", "repeat_k2"):
                ups, downs = [], []
                for it in range(a.reps):
                    with profile(activities=[ProfilerActivity.CUDA]) as prof:
                        run_case(case, r_pre, f"{case}|{pos}|{k}", False); torch.cuda.synchronize()
                    ks = sorted([e for e in prof.events() if e.device_type.name == "CUDA" and "fused_moe_kernel" in e.name],
                                key=lambda e: e.time_range.start)
                    if len(ks) >= 2:
                        ups.append(ks[-2].device_time); downs.append(ks[-1].device_time)
                rec = dict(case=case, pos=pos, k=k, P=a.P, up_us=statistics.median(ups), down_us=statistics.median(downs),
                           up_rng=[min(ups), max(ups)], down_rng=[min(downs), max(downs)], n=len(ups))
                out.append(rec)
                print(f"prof {case}|{pos}|{k} P={a.P}: up {rec['up_us']:.1f} us [{min(ups):.1f}-{max(ups):.1f}]  down {rec['down_us']:.1f} us [{min(downs):.1f}-{max(downs):.1f}]", flush=True)
    json.dump(out, open(os.path.join(a.out, f"x2_prof_P{a.P}.json"), "w"), indent=1)
if res:
    json.dump(res, open(os.path.join(a.out, "x2_times.json"), "w"), indent=1)
print("x2 done", flush=True)
