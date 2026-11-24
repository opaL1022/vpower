"""x3_attn_alt.py -- X3 (cont. 3): off-the-shelf decode-attention kernels vs FA3 (sgl_kernel) on the decode shape
(bs=128, ctx 1536, 32 q / 4 kv heads, d=128, bf16 KV) inside 40 / 48 SM green contexts and on the whole GPU.
The logical KV is identical for every page size: the page-1 pool of x3_fa3k.py (seed 3, scattered pages) is gathered
into page-P pools with a random physical page order, so every backend must reproduce the same attention output.
Backends (each wrapped in try/except; failures are reported, not hidden):
  fa3            sgl_kernel flash_attn_with_kvcache, page 1 (sm_margin 132-n) and page 256
  fi_cc          FlashInfer BatchDecodeWithPagedKVCacheWrapper, CUDA-core decode (use_tensor_cores=False), page 1 / 256
  fi_tc          same, use_tensor_cores=True (prefill kernel with q_len 1), page 1 / 256
  xqa            FlashInfer xqa (TRT-LLM XQA; page size must be 16..128) page 64 / 128, sm_count = partition size
Timing: L2 flushed + queue-ahead, plan() outside the timed region, 15 reps median. Effective % = 402.7 MB / t / 4,591.
usage: python x3_attn_alt.py --out DIR [--ncu "name|page|nsm,..."]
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

BS, CTX, HQ, HK, D = 128, 1536, 32, 4, 128
g = torch.Generator(device=dev); g.manual_seed(3)
kc = torch.randn(BS * CTX + 8, 1, HK, D, device=dev, dtype=torch.bfloat16, generator=g); vc = torch.randn(kc.shape, device=dev, dtype=torch.bfloat16, generator=g)
pt = torch.randperm(BS * CTX, device=dev, generator=g).to(torch.int32).view(BS, CTX)
q = torch.randn(BS, 1, HQ, D, device=dev, dtype=torch.bfloat16, generator=g)
sl = torch.full((BS,), CTX, device=dev, dtype=torch.int32)
KVB = BS * CTX * HK * D * 2 * 2
flush = torch.empty(256 << 20, dtype=torch.uint8, device=dev)
POOL = {}
def pool(P):
    """page-P pool [npages, P, HK, D] holding the same logical KV as the page-1 pool, physical pages shuffled"""
    if P in POOL: return POOL[P]
    if P == 1:
        POOL[1] = (kc, vc, pt); return POOL[1]
    npp = CTX // P; gp = torch.Generator(device=dev); gp.manual_seed(100 + P)
    perm = torch.randperm(BS * npp, device=dev, generator=gp)
    kl = kc[pt.view(-1).long()].view(BS * npp, P, HK, D); vl = vc[pt.view(-1).long()].view(BS * npp, P, HK, D)
    kp = torch.empty_like(kl); vp = torch.empty_like(vl); kp[perm] = kl; vp[perm] = vl
    POOL[P] = (kp, vp, perm.view(BS, npp).to(torch.int32)); return POOL[P]

from sgl_kernel.flash_attn import flash_attn_with_kvcache
def mk_fa3(P, nsm):
    k_, v_, t_ = pool(P); m = 0 if nsm >= NSM else NSM - nsm
    return lambda: flash_attn_with_kvcache(q=q, k_cache=k_, v_cache=v_, page_table=t_, cache_seqlens=sl, max_seqlen_q=1,
                                           softmax_scale=D ** -0.5, causal=True, num_splits=1, sm_margin=m).view(BS, HQ, D)
import flashinfer
FI_WS = {}
HND = {}
def hnd(P):
    if P not in HND:
        k_, v_, t_ = pool(P); HND[P] = (k_.transpose(1, 2).contiguous(), v_.transpose(1, 2).contiguous(), t_)
    return HND[P]
def mk_fi(P, nsm, tc, layout="NHD"):
    k_, v_, t_ = pool(P) if layout == "NHD" else hnd(P); npp = CTX // P
    ws = FI_WS.setdefault((tc, P, nsm), torch.empty(256 << 20, dtype=torch.uint8, device=dev))
    w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(ws, layout, use_tensor_cores=tc)
    indptr = torch.arange(0, BS + 1, device=dev, dtype=torch.int32) * npp
    last = torch.full((BS,), P, device=dev, dtype=torch.int32)
    with torch.cuda.stream(gc_stream(nsm)):
        w.plan(indptr, t_.reshape(-1).contiguous(), last, HQ, HK, D, P, q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16)
    qq = q.view(BS, HQ, D)
    return lambda: w.run(qq, (k_, v_))
def mk_xqa(P, nsm, layout="NHD"):
    k_, v_, t_ = pool(P) if layout == "NHD" else hnd(P)
    out = torch.empty(BS, 1, HQ, D, device=dev, dtype=torch.bfloat16)
    ws = torch.zeros(256 << 20, dtype=torch.uint8, device=dev); sem = torch.zeros(8 << 20, dtype=torch.uint32, device=dev)
    seq = sl.to(torch.uint32).view(BS, 1)
    def f():
        flashinfer.xqa(q.view(BS, 1, HQ, D), k_, v_, t_, seq, out, ws, sem, HK, P, q_scale=1.0, kv_scale=1.0,
                       sm_count=min(nsm, NSM), enable_pdl=False, kv_layout=layout)
        return out.view(BS, HQ, D)
    return f

def timed(fn, nsm, reps):
    s = gc_stream(nsm)
    with torch.cuda.stream(s):
        o = fn(); fn(); torch.cuda.synchronize(); ts = []
        for _ in range(reps):
            flush.zero_(); torch.cuda._sleep(2_000_000)
            e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
            e0.record(s); o = fn(); e1.record(s); torch.cuda.synchronize(); ts.append(e0.elapsed_time(e1) * 1e3)
    return statistics.median(ts), min(ts), max(ts), o

CASES = [("fa3", 1), ("fa3", 256), ("fi_cc", 1), ("fi_cc", 256), ("fi_tc", 1), ("fi_tc", 256), ("xqa", 64), ("xqa", 128),
         ("fi_tc_hnd", 256), ("fi_tc_hnd", 64), ("fi_cc_hnd", 256), ("xqa_hnd", 64), ("xqa_hnd", 128)]
if os.environ.get("X3A_CASES"): CASES = [(c.split(":")[0], int(c.split(":")[1])) for c in os.environ["X3A_CASES"].split(",")]
def make(name, P, nsm):
    if name == "fa3": return mk_fa3(P, nsm)
    if name == "fi_cc": return mk_fi(P, nsm, False)
    if name == "fi_tc": return mk_fi(P, nsm, True)
    if name == "fi_tc_hnd": return mk_fi(P, nsm, True, "HND")
    if name == "fi_cc_hnd": return mk_fi(P, nsm, False, "HND")
    if name == "xqa_hnd": return mk_xqa(P, nsm, "HND")
    return mk_xqa(P, nsm)

ref = timed(mk_fa3(1, NSM), NSM, 3)[3].float().clone()
if a.ncu:
    for item in a.ncu.split(","):
        name, P, nsm = item.split("|"); P = int(P); nsm = int(nsm)
        fn = make(name, P, nsm); s = gc_stream(nsm)
        with torch.cuda.stream(s):
            fn(); torch.cuda.synchronize()
            torch.cuda.nvtx.range_push("x3a"); torch.cuda.nvtx.range_push(f"{name}|{P}|{nsm}")
            fn(); torch.cuda.synchronize(); torch.cuda.nvtx.range_pop(); torch.cuda.nvtx.range_pop()
    print("x3a ncu done", flush=True); sys.exit(0)
for name, P in CASES:
    for nsm in (40, 48, 132):
        try:
            fn = make(name, P, nsm)
            med, lo, hi, o = timed(fn, nsm, a.reps)
            o = o.float(); rel = float((o - ref).abs().max() / ref.abs().max())
            r = dict(name=name, page=P, nsm=nsm, us=med, us_min=lo, us_max=hi, pct=KVB / med / 1e3 / 4591 * 100,
                     bitwise=bool(torch.equal(o, ref)), max_rel=rel, nan=bool(torch.isnan(o).any()))
        except Exception as ex:
            r = dict(name=name, page=P, nsm=nsm, error=f"{type(ex).__name__}: {str(ex)[:300]}")
            traceback.print_exc()
        print(json.dumps(r), flush=True)
        with open(os.path.join(a.out, "x3a.jsonl"), "a") as f: f.write(json.dumps(r) + "\n")
print("x3a done", flush=True)
