"""x3_fa3k.py -- X3 (cont.): time an FA3 build variant (vp_<V>.so from jobs/x3fb.job.sh, op namespace sgl_kernel_vp) or
the stock sgl_kernel FA3 on the decode shape of x3_fa3.py (bs=128, ctx 1536, 32/4 heads, d=128, page_size 1, scattered
pages; same seed -> same inputs in every process), at 40/48/132 SM with sm_margin 0 and 132-n.
Saves each output to OUT/o_<tag>_<nsm>_m<margin>.pt; --compare prints bitwise / max-rel of every saved output
against o_stock_132_m0.pt.
usage: python x3_fa3k.py --out DIR --lib {stock|/path/vp_X.so} --tag X      |   python x3_fa3k.py --out DIR --compare
"""
import argparse, ctypes, glob, json, os, statistics, sys, types
import torch
from torch.cuda.streams import ExternalStream
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--lib", default="stock")
ap.add_argument("--tag", default="stock"); ap.add_argument("--reps", type=int, default=15); ap.add_argument("--compare", action="store_true")
ap.add_argument("--ncu", action="store_true")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
if a.compare:
    ref = torch.load(os.path.join(a.out, "o_stock_132_m0.pt"))
    for f in sorted(glob.glob(os.path.join(a.out, "o_*.pt"))):
        o = torch.load(f); eq = bool(torch.equal(o, ref))
        rel = float((o.float() - ref.float()).abs().max() / ref.float().abs().max())
        print(json.dumps({"file": os.path.basename(f), "bitwise": eq, "max_rel": rel, "nan": bool(torch.isnan(o).any())}), flush=True)
    sys.exit(0)
dev = torch.device("cuda"); NSM = torch.cuda.get_device_properties(0).multi_processor_count
if a.lib == "stock":
    from sgl_kernel.flash_attn import flash_attn_with_kvcache as fa
else:
    torch.ops.load_library(a.lib)
    import sgl_kernel
    src = open(os.path.join(os.path.dirname(sgl_kernel.__file__), "flash_attn.py")).read()
    src = src.replace("torch.ops.sgl_kernel.", "torch.ops.sgl_kernel_vp.")
    src = src.replace("from sgl_kernel import flash_ops", "pass")
    mod = types.ModuleType("vp_flash_attn"); exec(compile(src, "vp_flash_attn.py", "exec"), mod.__dict__)
    fa = mod.flash_attn_with_kvcache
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
def call(m):
    return fa(q=q, k_cache=kc, v_cache=vc, page_table=pt, cache_seqlens=sl, max_seqlen_q=1, softmax_scale=D ** -0.5,
              causal=True, num_splits=1, sm_margin=m)
if a.ncu:
    for nsm in (40, 132):
        s = gc_stream(nsm); m = 0 if nsm >= NSM else NSM - nsm
        with torch.cuda.stream(s):
            call(m); torch.cuda.synchronize()
            torch.cuda.nvtx.range_push("x3k"); torch.cuda.nvtx.range_push(f"{a.tag}|{nsm}")
            call(m); torch.cuda.synchronize(); torch.cuda.nvtx.range_pop(); torch.cuda.nvtx.range_pop()
    sys.exit(0)
for nsm in (40, 48, 132):
    for m in sorted({0, NSM - nsm}):
        s = gc_stream(nsm)
        try:
            with torch.cuda.stream(s):
                o = call(m); call(m); torch.cuda.synchronize(); ts = []
                for _ in range(a.reps):
                    flush.zero_(); torch.cuda._sleep(2_000_000)
                    e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
                    e0.record(s); o = call(m); e1.record(s); torch.cuda.synchronize(); ts.append(e0.elapsed_time(e1) * 1e3)
        except Exception as ex:
            print(json.dumps({"tag": a.tag, "nsm": nsm, "margin": m, "error": f"{type(ex).__name__}: {str(ex)[:200]}"}), flush=True); continue
        med = statistics.median(ts)
        torch.save(o.cpu(), os.path.join(a.out, f"o_{a.tag}_{nsm}_m{m}.pt"))
        r = dict(tag=a.tag, nsm=nsm, margin=m, us=med, us_min=min(ts), us_max=max(ts), gbps=KVB / med / 1e3, pct=KVB / med / 1e3 / 4591 * 100)
        print(json.dumps(r), flush=True)
        with open(os.path.join(a.out, "x3k.jsonl"), "a") as f: f.write(json.dumps(r) + "\n")
