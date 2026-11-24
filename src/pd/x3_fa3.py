"""x3_fa3.py -- X3 (cont.): FA3 decode (flash_attn_with_kvcache, Qwen3-30B-A3B shape: bs=128, ctx 1536, 32 q / 4 kv
heads, d=128, page_size 1, scattered pages) inside a 40-SM green context, without touching the kernel source:
  sm_margin (FA3 sizes its persistent grid / split heuristic from multiProcessorCount - sm_margin; inside a green
  context the device still reports 132), num_splits, pack_gqa, and passing / not passing a scheduler_metadata built
  with the same arguments. Timed per call (L2 flushed, queue-ahead), eager on the green-context stream.
DRAM% = KV bytes (402.7 MB) / time / 4,591 GB/s (job 849202 peak). Numerics vs the whole-GPU default call.
usage: python x3_fa3.py --out DIR [--ncu LIST.json]
"""
import argparse, ctypes, json, os, statistics, sys, time
import torch
from torch.cuda.streams import ExternalStream

ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--ncu", default="")
ap.add_argument("--reps", type=int, default=15)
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
    assert int(sms[1]) == nsm
    STREAMS[nsm] = ExternalStream(stream_ptr=out[1], device=dev); return STREAMS[nsm]

from sgl_kernel.flash_attn import flash_attn_with_kvcache, get_scheduler_metadata
BS, CTX, HQ, HK, D = 128, 1536, 32, 4, 128
g = torch.Generator(device=dev); g.manual_seed(3)
kc = torch.randn(BS * CTX + 8, 1, HK, D, device=dev, dtype=torch.bfloat16, generator=g); vc = torch.randn(kc.shape, device=dev, dtype=torch.bfloat16, generator=g)
pt = torch.randperm(BS * CTX, device=dev, generator=g).to(torch.int32).view(BS, CTX)
q = torch.randn(BS, 1, HQ, D, device=dev, dtype=torch.bfloat16, generator=g)
sl = torch.full((BS,), CTX, device=dev, dtype=torch.int32)
KVB = BS * CTX * HK * D * 2 * 2
flush = torch.empty(256 << 20, dtype=torch.uint8, device=dev)
META = {}
def call(c):
    md = None
    if c.get("meta"):
        key = (c["splits"], c["pack"], c["margin"])
        if key not in META:
            META[key] = get_scheduler_metadata(BS, 1, CTX, HQ, HK, D, sl, qkv_dtype=torch.bfloat16, page_size=1, causal=True,
                                               num_splits=c["splits"], pack_gqa=c["pack"], sm_margin=c["margin"])
        md = META[key]
    return flash_attn_with_kvcache(q=q, k_cache=kc, v_cache=vc, page_table=pt, cache_seqlens=sl, max_seqlen_q=1,
                                   softmax_scale=D ** -0.5, causal=True, num_splits=c["splits"], pack_gqa=c["pack"],
                                   sm_margin=c["margin"], scheduler_metadata=md)
def name(c): return f"m{c['margin']}_s{c['splits']}_p{c['pack']}" + ("_meta" if c.get("meta") else "")
def timed(c, nsm, reps):
    s = gc_stream(nsm)
    with torch.cuda.stream(s):
        o = call(c); call(c); torch.cuda.synchronize(); ts = []
        for _ in range(reps):
            flush.zero_(); torch.cuda._sleep(2_000_000)
            e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
            e0.record(s); o = call(c); e1.record(s); torch.cuda.synchronize(); ts.append(e0.elapsed_time(e1) * 1e3)
    return statistics.median(ts), min(ts), max(ts), o

if a.ncu:
    for c, nsm in json.load(open(a.ncu)):
        s = gc_stream(nsm)
        with torch.cuda.stream(s):
            call(c); torch.cuda.synchronize()
            torch.cuda.nvtx.range_push("x3f"); torch.cuda.nvtx.range_push(f"{name(c)}|{nsm}")
            call(c); torch.cuda.synchronize(); torch.cuda.nvtx.range_pop(); torch.cuda.nvtx.range_pop()
    print("x3f ncu done", flush=True); sys.exit(0)

DEF = {"margin": 0, "splits": 0, "pack": None, "meta": False}
ref = timed(DEF, NSM, 3)[3].clone()
rows = []
def rec(c, nsm, reps=a.reps):
    try: med, lo, hi, o = timed(c, nsm, reps)
    except Exception as ex:
        print(f"skip {name(c)} {nsm}: {type(ex).__name__}: {str(ex)[:150]}", flush=True); return
    eq = bool(torch.equal(o, ref)); rel = float((o.float() - ref.float()).abs().max() / ref.float().abs().max())
    r = dict(cfg=name(c), raw=c, nsm=nsm, us=med, us_min=lo, us_max=hi, gbps=KVB / med / 1e3, pct=KVB / med / 1e3 / 4591 * 100, bitwise=eq, max_rel=rel)
    rows.append(r); print(json.dumps({k: v for k, v in r.items() if k != "raw"}), flush=True)
    with open(os.path.join(a.out, "x3f.jsonl"), "a") as f: f.write(json.dumps(r) + "\n")

for nsm in (40, 48, 132): rec(DEF, nsm)
for nsm in (40, 48):
    for margin in sorted({0, NSM - nsm, NSM - nsm // 2, NSM - 2 * nsm if NSM > 2 * nsm else 0}):
        for splits in (0, 1, 2, 3, 4, 6, 8):
            for pack in (None, True, False):
                for meta in (False, True):
                    rec({"margin": margin, "splits": splits, "pack": pack, "meta": meta}, nsm, reps=7)
best = {}
for nsm in (40, 48):
    rs = sorted([r for r in rows if r["nsm"] == nsm and r["cfg"] != name(DEF)], key=lambda r: r["us"])[:3]
    best[nsm] = [r["raw"] for r in rs]
    for c in best[nsm]: rec(c, nsm)                  # re-time finalists with full reps
json.dump([[DEF, n] for n in (40, 48, 132)] + [[c, n] for n in (40, 48) for c in best[n]], open(os.path.join(a.out, "x3f_ncu_list.json"), "w"))
print("x3f done", flush=True)
