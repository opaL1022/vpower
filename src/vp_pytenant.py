#!/usr/bin/env python3
"""vPower Python tenant: production decode-attention kernels (FlashInfer paged decode, sgl_kernel FA3) under the
transparent vGPU shim. Knows nothing about vPower; the SM slice comes from VP_GROUPS via LD_PRELOAD.

  python vp_pytenant.py --kind=fi_decode|fa3_decode|decstep|prefill [--batch=64 --ctx=4096 --experts=32 --tpe=8 --secs=4 --tag=A]

  decstep: one decode step = FA3 decode attention + MoE expert GEMMs (torch.bmm -> cuBLAS strided batched):
           gate_up W1[E, 2*1536, 4096] and down W2[E, 4096, 1536], tpe tokens per expert (bf16). experts=0 -> attention only.
  prefill: back-to-back 8192^3 bf16 matmul (tensor-core heavy).

Shapes follow Qwen3-235B attention: 64 query heads, 4 KV heads, head dim 128, bf16, page size 16.
Prints: TENANT,<tag>,<kind>,<sms>,<iters>,<wall>,<p50_ms>,<p99_ms>,<rate>  (same format as vp_tenant)
"""
import argparse, sys, time

import torch

ap = argparse.ArgumentParser()
ap.add_argument('--kind', default='fi_decode')
ap.add_argument('--batch', type=int, default=64)
ap.add_argument('--ctx', type=int, default=4096)
ap.add_argument('--secs', type=float, default=4)
ap.add_argument('--tag', default='A')
ap.add_argument('--experts', type=int, default=32)
ap.add_argument('--tpe', type=int, default=8)
ap.add_argument('--k', type=int, default=8192)   # prefill GEMM inner dim: smaller K = more memory traffic per FLOP
a = ap.parse_args()

HQ, HKV, D, PAGE = 64, 4, 128, 16
B, L = a.batch, a.ctx
dev = torch.device('cuda')
sms = torch.cuda.get_device_properties(0).multi_processor_count
print(f'[pytenant] {a.tag} kind={a.kind} sms_seen={sms} batch={B} ctx={L}', flush=True)

pages_per_seq = L // PAGE
npages = B * pages_per_seq
q = torch.randn(B, HQ, D, device=dev, dtype=torch.bfloat16)
kv_bytes = 2 * npages * PAGE * HKV * D * 2

if a.kind == 'fi_decode':
    import flashinfer
    kv = torch.randn(npages, 2, PAGE, HKV, D, device=dev, dtype=torch.bfloat16)  # NHD layout
    indptr = torch.arange(0, B + 1, device=dev, dtype=torch.int32) * pages_per_seq
    indices = torch.arange(npages, device=dev, dtype=torch.int32)
    last_len = torch.full((B,), PAGE, device=dev, dtype=torch.int32)
    ws = torch.empty(256 << 20, device=dev, dtype=torch.uint8)
    w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(ws, 'NHD')
    w.plan(indptr, indices, last_len, HQ, HKV, D, PAGE, q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16)
    step = lambda: w.run(q, kv)
elif a.kind == 'prefill':
    X = torch.randn(8192, a.k, device=dev, dtype=torch.bfloat16); Y = torch.randn(a.k, 8192, device=dev, dtype=torch.bfloat16)
    kv_bytes = (8192 * a.k * 2 + 8192 * 8192) * 2   # A + B read, C written (bf16): rough DRAM traffic per call
    step = lambda: torch.matmul(X, Y)
elif a.kind == 'decstep':
    from sgl_kernel.flash_attn import flash_attn_with_kvcache
    kc = torch.randn(npages, PAGE, HKV, D, device=dev, dtype=torch.bfloat16)
    vc = torch.randn(npages, PAGE, HKV, D, device=dev, dtype=torch.bfloat16)
    page_table = torch.arange(npages, device=dev, dtype=torch.int32).view(B, pages_per_seq)
    seqlens = torch.full((B,), L, device=dev, dtype=torch.int32)
    q4 = q.view(B, 1, HQ, D)
    E, T = a.experts, a.tpe
    if E:
        W1 = torch.randn(E, 2 * 1536, 4096, device=dev, dtype=torch.bfloat16)
        W2 = torch.randn(E, 4096, 1536, device=dev, dtype=torch.bfloat16)
        X1 = torch.randn(E, 4096, T, device=dev, dtype=torch.bfloat16)
        kv_bytes += (W1.numel() + W2.numel()) * 2
    def step():
        flash_attn_with_kvcache(q4, kc, vc, page_table=page_table, cache_seqlens=seqlens, causal=True)
        if E:
            h = torch.bmm(W1, X1)                       # [E, 3072, T]
            torch.bmm(W2, h[:, :1536, :])              # [E, 4096, T]
elif a.kind == 'fa3_decode':
    from sgl_kernel.flash_attn import flash_attn_with_kvcache
    kc = torch.randn(npages, PAGE, HKV, D, device=dev, dtype=torch.bfloat16)
    vc = torch.randn(npages, PAGE, HKV, D, device=dev, dtype=torch.bfloat16)
    page_table = torch.arange(npages, device=dev, dtype=torch.int32).view(B, pages_per_seq)
    seqlens = torch.full((B,), L, device=dev, dtype=torch.int32)
    q4 = q.view(B, 1, HQ, D)
    step = lambda: flash_attn_with_kvcache(q4, kc, vc, page_table=page_table, cache_seqlens=seqlens, causal=True)
else:
    sys.exit(f'unknown kind {a.kind}')

for _ in range(10):
    step()
torch.cuda.synchronize()
e1, e2 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
lat, t0 = [], time.time()
while time.time() - t0 < a.secs:
    e1.record(); step(); e2.record(); e2.synchronize()
    lat.append(e1.elapsed_time(e2))
wall = time.time() - t0
s = sorted(lat)
p50, p99 = s[len(s) // 2], s[len(s) * 99 // 100]
print(f'[pytenant] kv_bytes={kv_bytes} eff_TBps={kv_bytes / p50 / 1e9:.2f}', flush=True)
print(f'TENANT,{a.tag},{a.kind},{sms},{len(lat)},{wall:.3f},{p50:.4f},{p99:.4f},{len(lat) / wall:.4f}', flush=True)
