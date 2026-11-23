#!/usr/bin/env python3
"""Does GPC placement matter for the Qwen3-235B decode MoE kernel (DeepGEMM masked grouped GEMM)?

When the serving stack restricts DeepGEMM with set_num_sms(N), it only sets the CTA count; the hardware decides which
SMs the CTAs land on. Compare, at the same N:
  hw     : default context, set_num_sms(N)                    (what the stack does today)
  spread : green context = half of every GPC (groups 0..7), set_num_sms(N)
  conc   : green context = 4 whole GPCs (1,8,2,9,3,10,4,11), set_num_sms(N)
and the full GPU (132) as reference. Kernel: gate_up [E, 3072, 4096] then down [E, 4096, 1536], E=32 local experts,
T tokens per expert (masked), FP8 (falls back to BF16 if the FP8 path is unavailable).
Prints: QMOE,<arm>,<n_sms>,<dtype>,<T>,<p50_ms>,<TBps>
"""
import argparse, ctypes, os, time

import torch
import deep_gemm as dg

ap = argparse.ArgumentParser()
ap.add_argument('--tpe', type=int, default=8)
ap.add_argument('--experts', type=int, default=32)
ap.add_argument('--iters', type=int, default=200)
ap.add_argument('--rounds', type=int, default=3)
a = ap.parse_args()

E, T, H, I = a.experts, a.tpe, 4096, 1536
MPAD = 64  # masked layout: rows allocated per expert
dev = torch.device('cuda')
torch.manual_seed(0)
lib = ctypes.CDLL(os.environ.get('VP_GC_LIB', 'vp_gc.so'))


def green_stream(groups):
    G = (ctypes.c_int * len(groups))(*groups)
    other = [g for g in range(16) if g not in groups][:1] or [0]
    O = (ctypes.c_int * len(other))(*other)
    out = (ctypes.c_ulonglong * 2)(); sms = (ctypes.c_int * 2)()
    rc = lib.vp_gc_streams(G, len(groups), O, len(other), out, sms)
    if rc != 0:
        raise RuntimeError(f'vp_gc_streams rc={rc}')
    return torch.cuda.ExternalStream(out[0], device=dev), sms[0]


def make_fp8():
    x1 = torch.randn(E, MPAD, H, device=dev, dtype=torch.bfloat16)
    w1 = torch.randn(E, 2 * I, H, device=dev, dtype=torch.bfloat16)
    x2 = torch.randn(E, MPAD, I, device=dev, dtype=torch.bfloat16)
    w2 = torch.randn(E, H, I, device=dev, dtype=torch.bfloat16)
    def tok(x):
        q, s = zip(*[dg.per_token_cast_to_fp8(x[e]) for e in range(E)]) if hasattr(dg, 'per_token_cast_to_fp8') else (None, None)
        return torch.stack(q), torch.stack(s)
    def blk(w):
        q, s = zip(*[dg.per_block_cast_to_fp8(w[e]) for e in range(E)])
        return torch.stack(q), torch.stack(s)
    A1, A2, B1, B2 = tok(x1), tok(x2), blk(w1), blk(w2)
    d1 = torch.empty(E, MPAD, 2 * I, device=dev, dtype=torch.bfloat16)
    d2 = torch.empty(E, MPAD, H, device=dev, dtype=torch.bfloat16)
    m = torch.full((E,), T, device=dev, dtype=torch.int32)
    def step():
        dg.fp8_m_grouped_gemm_nt_masked(A1, B1, d1, m, T)
        dg.fp8_m_grouped_gemm_nt_masked(A2, B2, d2, m, T)
    return step, E * (2 * I * H + H * I) * 1  # FP8 weight bytes


def make_bf16():
    x1 = torch.randn(E, MPAD, H, device=dev, dtype=torch.bfloat16)
    w1 = torch.randn(E, 2 * I, H, device=dev, dtype=torch.bfloat16)
    x2 = torch.randn(E, MPAD, I, device=dev, dtype=torch.bfloat16)
    w2 = torch.randn(E, H, I, device=dev, dtype=torch.bfloat16)
    d1 = torch.empty(E, MPAD, 2 * I, device=dev, dtype=torch.bfloat16)
    d2 = torch.empty(E, MPAD, H, device=dev, dtype=torch.bfloat16)
    m = torch.full((E,), T, device=dev, dtype=torch.int32)
    fn = dg.m_grouped_bf16_gemm_nt_masked if hasattr(dg, 'm_grouped_bf16_gemm_nt_masked') else dg.bf16_m_grouped_gemm_nt_masked
    def step():
        fn(x1, w1, d1, m, T)
        fn(x2, w2, d2, m, T)
    return step, E * (2 * I * H + H * I) * 2


dtype = 'fp8'
try:
    step, wbytes = make_fp8(); step(); torch.cuda.synchronize()
except Exception as e:
    print(f'[qmoe] fp8 path unavailable ({type(e).__name__}: {str(e)[:160]}), using bf16', flush=True)
    dtype = 'bf16'; step, wbytes = make_bf16(); step(); torch.cuda.synchronize()

spread, n_sp = green_stream([0, 1, 2, 3, 4, 5, 6, 7])
conc, n_cc = green_stream([1, 8, 2, 9, 3, 10, 4, 11])
default = torch.cuda.Stream(device=dev)
print(f'[qmoe] dtype={dtype} E={E} T={T} weight_bytes={wbytes} spread_sms={n_sp} conc_sms={n_cc}', flush=True)


def bench(stream, n_sms):
    dg.set_num_sms(n_sms)
    with torch.cuda.stream(stream):
        for _ in range(20):
            step()
        e1, e2 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ts = []
        for _ in range(a.iters):
            e1.record(stream); step(); e2.record(stream); e2.synchronize(); ts.append(e1.elapsed_time(e2))
    ts.sort()
    return ts[len(ts) // 2]


arms = [('full', default, 132), ('hw64', default, 64), ('spread64', spread, 64), ('conc64', conc, 64),
        ('hw32', default, 32)]
for r in range(a.rounds):
    order = arms[:] if r % 2 == 0 else arms[::-1]
    for name, st, n in order:
        p = bench(st, n)
        print(f'QMOE,{name},{n},{dtype},{T},{p:.4f},{wbytes / p / 1e9:.2f}', flush=True)
dg.set_num_sms(132)

# Where does the hardware place a grid smaller than the SM count (1 block per SM)? Map SM id -> GPC with the striping
# measured on H200 (groups of 8 SMs from cuDevSmResourceSplitByCount; group g<8 and 7+g share GPC g; rem 124-131 = GPC0,
# 120-121 = GPC6, 122-123 = GPC7). GPC of an SM id is derived from vp_gc's group probe on this node.
def gpc_of_sm():
    m = {}
    for g in range(16):
        st, _ = green_stream([g])
        buf = (ctypes.c_int * 256)()
        n = lib.vp_gc_smids(ctypes.c_ulonglong(st.cuda_stream), buf, 256)
        gpc = g if g < 8 else (g - 7 if g < 15 else -1)
        for s in buf[:n]:
            m[s] = gpc
    for s in range(120, 132):  # remainder: 124-131 -> GPC0, 120-121 -> GPC6, 122-123 -> GPC7 (from the M2d clock map)
        if m.get(s, -1) == -1:
            m[s] = 0 if s >= 124 else (6 if s < 122 else 7)
    return m

try:
    smap = gpc_of_sm()
    for grid in (32, 64, 96, 108, 120):
        ids = (ctypes.c_int * grid)()
        lib.vp_gc_grid_smids(ctypes.c_ulonglong(default.cuda_stream), grid, ids)
        per = [0] * 8
        for s in ids:
            g = smap.get(s, -1)
            if g >= 0:
                per[g] += 1
        print(f'GRID,{grid},per_gpc={per},distinct_sms={len(set(ids))}', flush=True)
except Exception as e:
    print(f'[qmoe] grid placement probe failed: {e!r}', flush=True)
