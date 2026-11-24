"""x3_drain.py -- X3 drain diagnostic: per-CTA start / end (%globaltimer) of one launch of
   v6 decode attention (x3_v6.so, cfg 1402 + KVS) and SGLang fused_moe up / down (Triton source + 2 timestamp stores),
on 40 SM and the whole GPU (same problems as x3_swap.py / x3_moe.py). Per launch: span D = max(end) - min(start),
peak / mean CTAs in flight, CTA occupancy in the last 10% of D relative to the middle 80%, and the drain share
(last CTA start -> last CTA end) / D. usage: python x3_drain.py --out DIR"""
import os, sys, json, inspect, importlib.util
here = os.path.dirname(os.path.abspath(__file__))
OUTD = sys.argv[sys.argv.index("--out") + 1]
sys.argv = ["x3_moe.py", "--out", OUTD]
_src = open(os.path.join(here, "x3_moe.py")).read()
exec(compile(_src[:_src.index("if a.ncu:")], "x3_moe.py", "exec"))   # defines run(), gc_stream, K, problem tensors
import torch, numpy as np

def stats(ts, label):
    ts = ts[(ts[:, 0] > 0)]
    st = ts[:, 0].astype(np.float64); en = np.where(ts[:, 1] > 0, ts[:, 1], ts[:, 0]).astype(np.float64)
    t0, t1 = st.min(), en.max(); D = t1 - t0
    grid = np.linspace(t0, t1, 2001); act = np.array([((st <= x) & (en > x)).sum() for x in grid])
    mid = act[(grid >= t0 + 0.1 * D) & (grid <= t0 + 0.9 * D)].mean(); tail = act[grid >= t0 + 0.9 * D].mean()
    head = act[grid <= t0 + 0.1 * D].mean()
    r = dict(kernel=label, ctas=int(len(st)), span_us=D / 1e3, peak_active=int(act.max()), mean_active=float(act.mean()),
             mid_active=float(mid), tail10_active=float(tail), tail10_occ_vs_mid=float(tail / mid) if mid else 0,
             head10_occ_vs_mid=float(head / mid) if mid else 0, drain_us=(t1 - st.max()) / 1e3, drain_share=float((t1 - st.max()) / D),
             first_end_share=float((en.min() - t0) / D), sms=int(len(np.unique(ts[:, 2]))))
    # time lost vs a perfectly full machine at the middle occupancy
    r["lost_share_vs_mid"] = float(1 - act.mean() / mid) if mid else 0
    print(json.dumps(r), flush=True)
    with open(os.path.join(OUTD, "drain.jsonl"), "a") as f: f.write(json.dumps(r) + "\n")

# ---- fused_moe with timestamps: start after the num_tokens_post_padded load (pid known), end at the function end
TS_START = '''    if TS_ADDR != 0:
        _tsp = tl.full([1], TS_ADDR, tl.int64).to(tl.pointer_type(tl.int64))
        _t = tl.inline_asm_elementwise("mov.u64 $0, %globaltimer;", "=l,r", [tl.full([1], 0, tl.int32)], dtype=tl.int64, is_pure=False, pack=1)
        _sid = tl.inline_asm_elementwise("mov.u32 $0, %smid;", "=r,r", [tl.full([1], 0, tl.int32)], dtype=tl.int32, is_pure=False, pack=1)
        tl.store(_tsp + 3 * pid + tl.arange(0, 1), _t)
        tl.store(_tsp + 3 * pid + 2 + tl.arange(0, 1), _sid.to(tl.int64))
'''
TS_END = '''    if TS_ADDR != 0:
        _tsp2 = tl.full([1], TS_ADDR, tl.int64).to(tl.pointer_type(tl.int64))
        _t2 = tl.inline_asm_elementwise("mov.u64 $0, %globaltimer;", "=l,r", [tl.full([1], 0, tl.int32)], dtype=tl.int64, is_pure=False, pack=1)
        tl.store(_tsp2 + 3 * pid + 1 + tl.arange(0, 1), _t2)
'''
ts_src = src.replace("def fused_moe_kernel(", "def fused_moe_kernel_ts(")
ts_src = ts_src.replace(anchor_sig, anchor_sig + "    TS_ADDR: tl.constexpr = 0,\n")
ts_src = ts_src.replace(anchor_body, anchor_body + TS_START)
ts_src = ts_src.rstrip("\n") + "\n" + TS_END
modt = os.path.join(OUTD, "x3_moe_tskernel.py")
open(modt, "w").write("import triton\nimport triton.language as tl\n"
                      "from sglang.kernels.ops.moe.fused_moe_triton_kernels import write_zeros_to_output\n\n" + ts_src)
spt = importlib.util.spec_from_file_location("x3_moe_tskernel", modt); TSM = importlib.util.module_from_spec(spt); spt.loader.exec_module(TSM)
tsbuf = torch.zeros(3 * 65536, dtype=torch.int64, device=dev)

def moe_once(gemm, nsm):
    cfg = dict(BASE[gemm]); tma = cfg.pop("USE_TMA", False); cfg["TS_ADDR"] = tsbuf.data_ptr()
    s = gc_stream(nsm)
    with torch.cuda.stream(s):
        for rep in range(3):
            tsbuf.zero_(); flush.zero_(); torch.cuda.synchronize()
            K.fused_moe_kernel = TSM.fused_moe_kernel_ts
            try:
                if gemm == "up":
                    C = torch.empty(TOT, 2 * I, device=dev, dtype=torch.bfloat16)
                    INVOKE_ORIG(a1, w1, None, C, a1s, s1, None, tw, tk, sorted_ids, expert_ids, ntp, False, TOP, cfg, compute_type=tl.bfloat16,
                                use_fp8_w8a8=True, use_int8_w8a8=False, use_int8_w8a16=False, use_int4_w4a16=False, per_channel_quant=False,
                                block_shape=[128, 128], c_sorted=True, b_use_tma=tma, filter_expert=True)
                else:
                    C = torch.empty(M, TOP, H, device=dev, dtype=torch.bfloat16)
                    INVOKE_ORIG(a2, w2, None, C, a2s, s2, None, tw, tk, sorted_ids, expert_ids, ntp, True, 1, cfg, compute_type=tl.bfloat16,
                                use_fp8_w8a8=True, use_int8_w8a8=False, use_int8_w8a16=False, use_int4_w4a16=False, per_channel_quant=False,
                                block_shape=[128, 128], a_use_tma=tma, b_use_tma=tma, filter_expert=True)
            finally:
                K.fused_moe_kernel = ORIG
            torch.cuda.synchronize()
    stats(tsbuf.view(-1, 3).cpu().numpy(), f"fused_moe_{gemm}@{nsm}")

# ---- v6
sys.path.insert(0, here)
from x3_v6py import V6, lib as v6lib
import ctypes
L = v6lib(); L.vp6_set_ts.argtypes = [ctypes.c_ulonglong]; L.vp6_set_ts.restype = ctypes.c_int
BS, CTX, HQ, HK, Dh, P = 128, 1536, 32, 4, 128, 256
gq = torch.Generator(device=dev); gq.manual_seed(3)
npg = BS * CTX // P
kp = torch.randn(npg + 8, P, HK, Dh, device=dev, dtype=torch.bfloat16, generator=gq); vp = torch.randn_like(kp)
pt = torch.randperm(npg, device=dev, generator=gq).to(torch.int32).view(BS, CTX // P)
sl = torch.full((BS,), CTX, device=dev, dtype=torch.int32)
q3 = torch.randn(BS, HQ, Dh, device=dev, dtype=torch.bfloat16, generator=gq)
def v6_once(nsm, cfg=1402, flags=1):
    k = V6(BS, HQ, Dh, 1, cfg, dev, flags, 0)
    s = gc_stream(nsm)
    with torch.cuda.stream(s):
        k(q3, kp, vp, pt, sl, Dh ** -0.5); torch.cuda.synchronize()
        L.vp6_set_ts(tsbuf.data_ptr())
        for rep in range(3):
            tsbuf.zero_(); flush.zero_(); torch.cuda.synchronize()
            k(q3, kp, vp, pt, sl, Dh ** -0.5); torch.cuda.synchronize()
        L.vp6_set_ts(0)
    stats(tsbuf.view(-1, 3).cpu().numpy(), f"v6_{cfg}_f{flags}@{nsm}")

for nsm in (40, 132):
    v6_once(nsm)
    for gemm in ("up", "down"):
        try: moe_once(gemm, nsm)
        except Exception as e: print(f"moe {gemm}@{nsm} failed: {type(e).__name__}: {str(e)[-400:]}", flush=True)
print("x3drain done", flush=True)
