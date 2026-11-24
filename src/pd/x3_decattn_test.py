"""x3_decattn_test.py -- correctness gate for pyhook10/vp_dec_attn.py before serving: variable per-request lengths
(1 .. 4096, non-full last pages), page 256, scattered pages, bf16; compares against sgl_kernel FA3 with the same
arguments SGLang's FlashAttentionBackend.forward_decode passes, eagerly and replayed from a CUDA graph.
usage: PYTHONPATH=src/pyhook10 python x3_decattn_test.py"""
import json, os, sys, torch
import vp_dec_attn as vda
from sgl_kernel.flash_attn import flash_attn_with_kvcache
dev = torch.device("cuda"); g = torch.Generator(device=dev); g.manual_seed(11)
HQ, HK, D, P = 32, 4, 128, 256
res = []
for bs in (1, 7, 64, 128):
    lens = torch.randint(1, 4097, (bs,), device=dev, generator=g).to(torch.int32); lens[0] = 1
    if bs > 1: lens[1] = 256; lens[-1] = 4096
    npg = (lens + P - 1) // P; maxp = 16
    total = int(npg.sum()) + 8
    kc = torch.randn(total, P, HK, D, device=dev, dtype=torch.bfloat16, generator=g); vc = torch.randn_like(kc)
    perm = torch.randperm(total, device=dev, generator=g).to(torch.int32)
    pt = torch.zeros(bs, maxp, device=dev, dtype=torch.int32); o = 0
    for i in range(bs):
        n = int(npg[i]); pt[i, :n] = perm[o:o + n]; o += n
    q = torch.randn(bs, HQ, D, device=dev, dtype=torch.bfloat16, generator=g)
    cu = torch.arange(0, bs + 1, device=dev, dtype=torch.int32)
    ref = flash_attn_with_kvcache(q=q, k_cache=kc, v_cache=vc, page_table=pt, cache_seqlens=lens, cu_seqlens_q=cu, max_seqlen_q=1,
                                  softmax_scale=D ** -0.5, causal=True).view(bs, HQ, D).float()
    assert vda.supported(q, kc, vc, pt, lens) is None
    out = vda.decode(q, kc, vc, pt, lens, D ** -0.5).float()
    rel = float((out - ref).abs().max() / ref.abs().max())
    # CUDA graph capture + replay with new lengths
    s = torch.cuda.Stream(); buf = torch.empty(bs, HQ, D, device=dev, dtype=torch.bfloat16)
    with torch.cuda.stream(s):
        vda.decode(q, kc, vc, pt, lens, D ** -0.5, out=buf); torch.cuda.synchronize()
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr, stream=s):
            vda.decode(q, kc, vc, pt, lens, D ** -0.5, out=buf)
    lens2 = torch.clamp(lens - 37, min=1); lens.copy_(lens2)
    gr.replay(); torch.cuda.synchronize()
    ref2 = flash_attn_with_kvcache(q=q, k_cache=kc, v_cache=vc, page_table=pt, cache_seqlens=lens, cu_seqlens_q=cu, max_seqlen_q=1,
                                   softmax_scale=D ** -0.5, causal=True).view(bs, HQ, D).float()
    rel2 = float((buf.float() - ref2).abs().max() / ref2.abs().max())
    r = dict(bs=bs, max_rel_eager=rel, max_rel_graph=rel2, nan=bool(torch.isnan(out).any() or torch.isnan(buf).any()))
    print(json.dumps(r), flush=True); res.append(r)
ok = all(r["max_rel_eager"] < 1e-2 and r["max_rel_graph"] < 1e-2 and not r["nan"] for r in res)
print("DECATTN_TEST", "PASS" if ok else "FAIL", flush=True)
sys.exit(0 if ok else 1)
