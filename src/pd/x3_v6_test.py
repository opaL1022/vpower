"""x3_v6_test.py -- correctness of x3_v6.so vs FA3: variable lengths 1..4096, page 256, scattered pages, bs 1/7/64/128,
every compiled cfg x splits {1,2,4}; eager and CUDA-graph replay with changed lengths. Prints DECATTN_V6 PASS/FAIL."""
import json, sys, torch
from x3_v6py import V6, V7, V8, V9
from sgl_kernel.flash_attn import flash_attn_with_kvcache
dev = torch.device("cuda"); g = torch.Generator(device=dev); g.manual_seed(11)
HQ, HK, D, P = 32, 4, 128, 256
ok = True
for bs in (1, 7, 64, 128):
    lens = torch.randint(1, 4097, (bs,), device=dev, generator=g).to(torch.int32); lens[0] = 1
    if bs > 1: lens[1] = 256; lens[-1] = 4096
    npg = (lens + P - 1) // P; maxp = 16; total = int(npg.sum()) + 8
    kc = torch.randn(total, P, HK, D, device=dev, dtype=torch.bfloat16, generator=g); vc = torch.randn_like(kc)
    perm = torch.randperm(total, device=dev, generator=g).to(torch.int32)
    pt = torch.zeros(bs, maxp, device=dev, dtype=torch.int32); o = 0
    for i in range(bs):
        n = int(npg[i]); pt[i, :n] = perm[o:o + n]; o += n
    q = torch.randn(bs, HQ, D, device=dev, dtype=torch.bfloat16, generator=g)
    ref = flash_attn_with_kvcache(q=q, k_cache=kc, v_cache=vc, page_table=pt, cache_seqlens=lens, cu_seqlens_q=torch.arange(0, bs + 1, device=dev, dtype=torch.int32), max_seqlen_q=1,
                                  softmax_scale=D ** -0.5, causal=True).view(bs, HQ, D).float()
    vlist = [(c, 0, 0) for c in (402, 1202, 1203, 1402, 1403, 11102, 11103, 11104, 11202, 11203, 11402)]
    vlist += [(c, f, p) for c in (1402, 1203, 11202) for f in (1, 2, 3) for p in (5, 40, 120)]
    vlist += [(c, f, 0) for c in (1402, 1203, 11202, 1802, 11402, 11102) for f in (4, 5)]
    vlist += [(c, f, p) for c in (1803, 11403) for f in (5, 7) for p in (40, 132)]
    vlist += [(c, f, 0) for c in (1402, 11202, 1203) for f in (17, 21)]
    vlist += [(c, f, 0) for c in (1402, 1203) for f in (33, 37)]
    vlist += [(c, f, 0) for c in (1402, 1203, 11202) for f in (65, 69)]
    vlist = [(c, 0, p, "v9") for c in (10402, 10202, 10203, 20202, 20203, 10403, 20103, 20104) for p in (1, 7, 120)] + [(c, 0, 0, "v8") for c in (1402, 1404, 3404, 3403, 4403, 1204, 5204, 6203, 1802, 2802)] + [(c, f, p, "v7") for c in (12, 13, 14, 16, 22, 23) for f, p in ((0, 0), (16, 0), (2, 40), (18, 120))] + [(c, f, p, "v6") for c, f, p in vlist]
    for cfg, fl, pg, kind in vlist:
        for sp in (1, 2, 4):
            k = {"v7": V7, "v8": V8, "v9": V9}.get(kind, V6)(bs, HQ, D, sp, cfg, dev, fl, pg)
            out = k(q, kc, vc, pt, lens, D ** -0.5).float()
            rel = float((out - ref).abs().max() / ref.abs().max()); nan = bool(torch.isnan(out).any())
            r = dict(kind=kind, bs=bs, cfg=cfg, flags=fl, pgrid=pg, splits=sp, max_rel=rel, nan=nan)
            if rel > 1e-2 or nan: ok = False
            if (cfg in (1402, 3404, 20202) and fl in (0, 3)) or rel > 1e-2 or nan: print(json.dumps(r), flush=True)
    # graph replay
    k = V6(bs, HQ, D, 2, 1404, dev); s = torch.cuda.Stream(); buf = torch.empty(bs, HQ, D, device=dev, dtype=torch.bfloat16)
    with torch.cuda.stream(s):
        k(q, kc, vc, pt, lens, D ** -0.5, out=buf); torch.cuda.synchronize()
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr, stream=s): k(q, kc, vc, pt, lens, D ** -0.5, out=buf)
    lens.copy_(torch.clamp(lens - 37, min=1)); gr.replay(); torch.cuda.synchronize()
    ref2 = flash_attn_with_kvcache(q=q, k_cache=kc, v_cache=vc, page_table=pt, cache_seqlens=lens, cu_seqlens_q=torch.arange(0, bs + 1, device=dev, dtype=torch.int32), max_seqlen_q=1,
                                   softmax_scale=D ** -0.5, causal=True).view(bs, HQ, D).float()
    rel2 = float((buf.float() - ref2).abs().max() / ref2.abs().max()); print(json.dumps(dict(bs=bs, graph_rel=rel2)), flush=True)
    if rel2 > 1e-2: ok = False
print("DECATTN_V6", "PASS" if ok else "FAIL", flush=True); sys.exit(0 if ok else 1)
