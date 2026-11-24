"""vp_dec_attn.py -- vPower X3 decode attention "v3" for SGLang 0.5.19 serving (loaded by pyhook10/sitecustomize.py).
GQA split-free decode, one Triton program per (request, kv head): the GQA q heads (<= 16) form a 16-row tile (FA3 pads
them to 64 rows), K/V tiles come in with TMA from the paged pool (page 256: a BLOCK_N-row tile of one kv head inside a
page is one 2-D box of the [pages*256, kv_heads*head_dim] view). Per-request cache_seqlens, masked tail block.
Microbench: MEASURE.md X3 (cont. 4) v3 -- 40 SM 158.9 us vs FA3 217.1 us, whole GPU 106.3 vs 119.3 (bs 128, ctx 1536).
"""
import os
import torch
import triton
import triton.language as tl

BLOCK_N = int(os.environ.get("VP_DEC_ATTN_BN", "128"))
NUM_WARPS = int(os.environ.get("VP_DEC_ATTN_WARPS", "4"))
NUM_STAGES = int(os.environ.get("VP_DEC_ATTN_STAGES", "2"))


@triton.jit
def _vp_dec_kernel(Q, KD, VD, PT, SL, Out, scale_log2, npages,
                   stride_qb, stride_qh, stride_ptb, stride_ob, stride_oh,
                   GQA: tl.constexpr, D: tl.constexpr, BH: tl.constexpr, BLOCK_N: tl.constexpr,
                   PAGE: tl.constexpr, NPP2: tl.constexpr):
    b = tl.program_id(0); hk = tl.program_id(1)
    offs_h = tl.arange(0, BH); offs_d = tl.arange(0, D); offs_n = tl.arange(0, BLOCK_N); offs_p = tl.arange(0, NPP2)
    hmask = offs_h < GQA
    q = tl.load(Q + b * stride_qb + (hk * GQA + offs_h)[:, None] * stride_qh + offs_d[None, :], mask=hmask[:, None], other=0.0)
    seqlen = tl.load(SL + b)
    pages = tl.load(PT + b * stride_ptb + offs_p, mask=offs_p < npages, other=0)
    m_i = tl.full([BH], -float("inf"), tl.float32); l_i = tl.zeros([BH], tl.float32)
    acc = tl.zeros([BH, D], tl.float32)
    for n0 in range(0, seqlen, BLOCK_N):
        page = tl.sum(tl.where(offs_p == n0 // PAGE, pages, 0), 0)
        r0 = page * PAGE + (n0 % PAGE)
        k = KD.load([r0, hk * D])
        v = VD.load([r0, hk * D])
        s = tl.dot(q, tl.trans(k)) * scale_log2
        s = tl.where((n0 + offs_n)[None, :] < seqlen, s, -float("inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        p = tl.exp2(s - m_new[:, None])
        alpha = tl.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new
    o = acc / tl.where(l_i > 0, l_i, 1.0)[:, None]
    tl.store(Out + b * stride_ob + (hk * GQA + offs_h)[:, None] * stride_oh + offs_d[None, :], o.to(Out.dtype.element_ty), mask=hmask[:, None])


_DESC = {}
_ALLOC = [False]


def _desc(cache, hk, d, bn):
    key = (cache.data_ptr(), tuple(cache.shape), bn)
    dd = _DESC.get(key)
    if dd is None:
        from triton.tools.tensor_descriptor import TensorDescriptor
        v2 = cache.view(-1, hk * d)
        dd = TensorDescriptor(v2, v2.shape, v2.stride(), [bn, d])
        _DESC[key] = dd
    return dd


def supported(q, k_cache, v_cache, page_table, cache_seqlens):
    """q [bs, hq, d] bf16, k/v_cache [pages, page, hk, d] bf16 contiguous, page_table [bs, n] int32, seqlens [bs] int32"""
    if q.dim() != 3 or k_cache.dim() != 4 or page_table is None or cache_seqlens is None:
        return "shape"
    bs, hq, d = q.shape
    _, page, hk, dk = k_cache.shape
    if q.dtype != torch.bfloat16 or k_cache.dtype != torch.bfloat16 or v_cache.dtype != torch.bfloat16:
        return "dtype"
    if d != 128 or dk != 128 or v_cache.shape[-1] != 128 or page % BLOCK_N or page < BLOCK_N:
        return f"dims d={d} page={page}"
    if hq % hk or hq // hk > 16:
        return "gqa"
    if not (k_cache.is_contiguous() and v_cache.is_contiguous()) or q.stride(-1) != 1:
        return "layout"
    if page_table.dtype != torch.int32 or cache_seqlens.dtype != torch.int32 or page_table.shape[0] != bs or cache_seqlens.shape[0] != bs:
        return "meta"
    return None


def decode(q, k_cache, v_cache, page_table, cache_seqlens, softmax_scale, out=None):
    bs, hq, d = q.shape
    _, page, hk, _ = k_cache.shape
    if not _ALLOC[0]:
        triton.set_allocator(lambda size, align, stream: torch.empty(size, device="cuda", dtype=torch.int8))
        _ALLOC[0] = True
    if out is None:
        out = torch.empty(bs, hq, d, device=q.device, dtype=q.dtype)
    out3 = out.view(bs, hq, d)
    npages = page_table.shape[1]
    _vp_dec_kernel[(bs, hk)](
        q, _desc(k_cache, hk, d, BLOCK_N), _desc(v_cache, hk, d, BLOCK_N), page_table, cache_seqlens, out3,
        float(softmax_scale) * 1.4426950408889634, npages,
        q.stride(0), q.stride(1), page_table.stride(0), out3.stride(0), out3.stride(1),
        GQA=hq // hk, D=d, BH=16, BLOCK_N=BLOCK_N, PAGE=page, NPP2=max(2, triton.next_power_of_2(npages)),
        num_warps=NUM_WARPS, num_stages=NUM_STAGES)
    return out


# ---- v6: CUDA swap-AB mma.m16n8k16 decode kernel (src/pd/x3_v6.cu, MEASURE X3 cont. 7): the 8 GQA q heads are the
# N=8 MMA dimension, K/V tiles by 2-D tensor TMA from a producer warp. Faster than v3 on small partitions
# (40 SM 143 vs 157 us), slower on the whole GPU (108-112 vs 106 us) -> pyhook10 VP_DEC_ATTN=auto picks per partition.
# Library: VP_V6_LIB (built on the compute node: nvcc -O3 -arch=sm_90a -shared -Xcompiler -fPIC x3_v6.cu -lcuda).
# VP_V6_CFG = TMA*1000 + NW*100 + STAGES (default 1402: 4 consumer warps, BLOCK_N 64, 2 stages); VP_V6_L2PROMO (in the .so).
V6_CFG = int(os.environ.get("VP_V6_CFG", "1402"))
# VP_V6_FLAGS: 1 = separate K / V mbarriers (default; 40 SM 137 vs 144 us, MEASURE X3 cont. 9), 0 = single barrier
V6_FLAGS = int(os.environ.get("VP_V6_FLAGS", "1"))
V6_BN = 16 * ((V6_CFG // 100) % 10) * (2 if V6_CFG >= 10000 else 1)
_V6 = [None]


def _v6lib():
    if _V6[0] is None:
        import ctypes
        lib = ctypes.CDLL(os.environ["VP_V6_LIB"])
        lib.vp6_decode.restype = ctypes.c_int
        lib.vp6_decode.argtypes = [ctypes.c_ulonglong] * 8 + [ctypes.c_int] * 6 + [ctypes.c_float, ctypes.c_int, ctypes.c_ulonglong, ctypes.c_longlong]
        if V6_FLAGS:
            lib.vp6_decode2.restype = ctypes.c_int
            lib.vp6_decode2.argtypes = lib.vp6_decode.argtypes + [ctypes.c_int, ctypes.c_int]
        _V6[0] = lib
    return _V6[0]


def supported_v6(q, k_cache, v_cache, page_table, cache_seqlens):
    r = supported(q, k_cache, v_cache, page_table, cache_seqlens)
    if r is not None and not r.startswith("dims"):
        return r
    bs, hq, d = q.shape
    _, page, hk, dk = k_cache.shape
    if d != 128 or dk != 128 or page % V6_BN or page < V6_BN:
        return f"v6 dims d={d} page={page}"
    if hq != 8 * hk:
        return "v6 gqa!=8"
    if page_table.stride(1) != 1:
        return "v6 page_table stride"
    if not os.environ.get("VP_V6_LIB"):
        return "v6 no VP_V6_LIB"
    return None


def decode_v6(q, k_cache, v_cache, page_table, cache_seqlens, softmax_scale, out=None):
    bs, hq, d = q.shape
    pages, page, hk, _ = k_cache.shape
    qc = q if q.is_contiguous() else q.contiguous()
    if out is None:
        out = torch.empty(bs, hq, d, device=q.device, dtype=q.dtype)
    o3 = out.view(bs, hq, d)
    oc = o3 if o3.is_contiguous() else torch.empty(bs, hq, d, device=q.device, dtype=q.dtype)
    args = (qc.data_ptr(), k_cache.data_ptr(), v_cache.data_ptr(), page_table.data_ptr(),
            cache_seqlens.data_ptr(), oc.data_ptr(), 0, 0, bs, hq, hk, page_table.stride(0), page, 1,
            float(softmax_scale) * 1.4426950408889634, V6_CFG, torch.cuda.current_stream().cuda_stream, pages * page)
    lib = _v6lib()
    rc = lib.vp6_decode2(*args, V6_FLAGS & 1, 0) if V6_FLAGS else lib.vp6_decode(*args)
    if rc != 0:
        raise RuntimeError(f"vp6_decode rc={rc}")
    if oc is not o3:
        o3.copy_(oc)
    return out
