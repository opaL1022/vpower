"""x3_swap.py -- X3 (cont. 4): split-KV decode attention for GQA written so that the 8 q heads of a kv head do not get
padded to a 64-row MMA tile. Triton prototype (tl.dot needs every dim >= 16, so the head dim of the GEMM is 16 with 8
valid -> 2x padding instead of FA3's 8x).
  SWAP=1  S^T = K . Q^T   [BLOCK_N keys x 16 heads];  O^T += V^T . P^T  [128 x 16]   (keys / head_dim are the M dim)
  SWAP=0  S   = Q . K^T   [16 heads x BLOCK_N];        O   += P . V      [16 x 128]
  stage 1: grid (batch, kv_head, split) -> partial O (normalised) + lse per split; stage 2: combine over splits.
KV pool: page 256, NHD [num_pages, 256, kv_heads, 128], page table [batch, pages_per_seq] (FA3 page-256 interface).
Same logical KV as x3_fa3k.py / x3_attn_alt.py (seed 3); reference = FA3 page 1 on the whole GPU.
Sweep: per SM count (40 / 48 / 132) over BLOCK_N x splits x warps x stages x SWAP; time = stage 1 + stage 2.
usage: python x3_swap.py --out DIR [--ncu "cfg|nsm,..."]
"""
import argparse, ctypes, itertools, json, os, statistics, sys
import torch, triton, triton.language as tl
from torch.cuda.streams import ExternalStream

@triton.jit
def _stage1(Q, Kp, Vp, PT, MidO, MidL, sm_scale_log2,
            stride_qb, stride_qh, stride_kp, stride_ks, stride_kh, stride_ptb,
            stride_mb, stride_mh, stride_ms, Out, stride_ob, stride_oh, KD, VD,
            CTX: tl.constexpr, PAGE: tl.constexpr, GQA: tl.constexpr, D: tl.constexpr, BH: tl.constexpr,
            BLOCK_N: tl.constexpr, SPLITS: tl.constexpr, SWAP: tl.constexpr,
            PRE_PT: tl.constexpr = 0, NPP2: tl.constexpr = 8, USE_TMA: tl.constexpr = 0, WS: tl.constexpr = 0):
    b = tl.program_id(0); hk = tl.program_id(1); sp = tl.program_id(2)
    offs_h = tl.arange(0, BH); offs_d = tl.arange(0, D); offs_n = tl.arange(0, BLOCK_N)
    hmask = offs_h < GQA
    q = tl.load(Q + b * stride_qb + (hk * GQA + offs_h)[:, None] * stride_qh + offs_d[None, :], mask=hmask[:, None], other=0.0)
    L = CTX // SPLITS
    k_start = sp * L
    if SWAP:
        m_i = tl.full([BH], -float("inf"), tl.float32); l_i = tl.zeros([BH], tl.float32)
        acc = tl.zeros([D, BH], tl.float32)
        qt = tl.trans(q)                                   # [D, BH]
    else:
        m_i = tl.full([BH], -float("inf"), tl.float32); l_i = tl.zeros([BH], tl.float32)
        acc = tl.zeros([BH, D], tl.float32)
    if PRE_PT:
        # all page ids of this sequence in registers: no dependent global load inside the pipelined loop
        offs_p = tl.arange(0, NPP2)
        pages = tl.load(PT + b * stride_ptb + offs_p, mask=offs_p < CTX // PAGE, other=0)
    for n0 in tl.range(k_start, k_start + L, BLOCK_N, warp_specialize=WS):
        if PRE_PT:
            page = tl.sum(tl.where(offs_p == n0 // PAGE, pages, 0), 0)
        else:
            page = tl.load(PT + b * stride_ptb + n0 // PAGE)
        if USE_TMA:
            # TMA: the BLOCK_N rows of this kv head inside one page are a 2-D box of the [pages*PAGE, HK*D] view
            r0 = page * PAGE + (n0 % PAGE)
            k = KD.load([r0, hk * D])
            v = VD.load([r0, hk * D])
        else:
            row = page.to(tl.int64) * stride_kp + ((n0 % PAGE) + offs_n).to(tl.int64) * stride_ks + hk * stride_kh
            k = tl.load(Kp + row[:, None] + offs_d[None, :])     # [BLOCK_N, D]
            v = tl.load(Vp + row[:, None] + offs_d[None, :])
        if SWAP:
            s = tl.dot(k, qt) * sm_scale_log2                 # [BLOCK_N, BH]
            m_new = tl.maximum(m_i, tl.max(s, 0))
            p = tl.exp2(s - m_new[None, :])
            alpha = tl.exp2(m_i - m_new)
            l_i = l_i * alpha + tl.sum(p, 0)
            acc = acc * alpha[None, :] + tl.dot(tl.trans(v), p.to(v.dtype))   # [D, BH]
        else:
            s = tl.dot(q, tl.trans(k)) * sm_scale_log2        # [BH, BLOCK_N]
            m_new = tl.maximum(m_i, tl.max(s, 1))
            p = tl.exp2(s - m_new[:, None])
            alpha = tl.exp2(m_i - m_new)
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)               # [BH, D]
        m_i = m_new
    heads = hk * GQA + offs_h
    if SPLITS == 1 and not SWAP:
        # single split: write the final bf16 output directly, no combine kernel
        o = acc / l_i[:, None]
        tl.store(Out + b * stride_ob + heads[:, None] * stride_oh + offs_d[None, :], o.to(Out.dtype.element_ty), mask=hmask[:, None])
        return
    if SWAP:
        o = acc / l_i[None, :]                                 # [D, BH]
        tl.store(MidO + b * stride_mb + heads[None, :] * stride_mh + sp * stride_ms + offs_d[:, None], o, mask=hmask[None, :])
    else:
        o = acc / l_i[:, None]
        tl.store(MidO + b * stride_mb + heads[:, None] * stride_mh + sp * stride_ms + offs_d[None, :], o, mask=hmask[:, None])
    tl.store(MidL + (b * stride_mb + heads * stride_mh) // D + sp, m_i + tl.log2(l_i), mask=hmask)

@triton.jit
def _stage2(MidO, MidL, Out, stride_mb, stride_mh, stride_ms, stride_ob, stride_oh,
            D: tl.constexpr, SPLITS: tl.constexpr, SP2: tl.constexpr):
    b = tl.program_id(0); h = tl.program_id(1)
    offs_s = tl.arange(0, SP2); offs_d = tl.arange(0, D); smask = offs_s < SPLITS
    lse = tl.load(MidL + (b * stride_mb + h * stride_mh) // D + offs_s, mask=smask, other=-float("inf"))
    m = tl.max(lse, 0); w = tl.exp2(lse - m); w = w / tl.sum(w, 0)
    o = tl.load(MidO + b * stride_mb + h * stride_mh + offs_s[:, None] * stride_ms + offs_d[None, :], mask=smask[:, None], other=0.0)
    tl.store(Out + b * stride_ob + h * stride_oh + offs_d, tl.sum(o * w[:, None], 0).to(Out.dtype.element_ty))


@triton.jit
def _stage1_ms(Q, Kp, Vp, PT, MidO, MidL, sm_scale_log2,
               stride_qb, stride_qh, stride_kp, stride_ks, stride_ptb,
               stride_mb, stride_mh, stride_ms, Out, stride_ob, stride_oh, KD, VD,
               CTX: tl.constexpr, PAGE: tl.constexpr, GQA: tl.constexpr, D: tl.constexpr, NS: tl.constexpr,
               BLOCK_N: tl.constexpr, SPLITS: tl.constexpr, NPP2: tl.constexpr, USE_TMA: tl.constexpr):
    """v5: one CTA = NS adjacent kv heads of one batch row (NS KV streams). The q rows of the NS heads (NS*GQA rows)
    are laid out block-diagonally against the [BLOCK_N, NS*D] K/V tile, so S = Qbd . K^T gives every row its own
    head's scores (no padded rows when NS*GQA = 16) and O = P . V keeps the diagonal blocks."""
    b = tl.program_id(0); hg = tl.program_id(1); sp = tl.program_id(2)
    BH: tl.constexpr = NS * GQA
    DW: tl.constexpr = NS * D
    offs_r = tl.arange(0, BH); offs_c = tl.arange(0, DW); offs_n = tl.arange(0, BLOCK_N)
    diag = (offs_c[None, :] // D) == (offs_r[:, None] // GQA)            # [BH, DW]
    q = tl.load(Q + b * stride_qb + (hg * BH + offs_r)[:, None] * stride_qh + (offs_c % D)[None, :], mask=diag, other=0.0)
    L = CTX // SPLITS
    k_start = sp * L
    offs_p = tl.arange(0, NPP2)
    pages = tl.load(PT + b * stride_ptb + offs_p, mask=offs_p < CTX // PAGE, other=0)
    m_i = tl.full([BH], -float("inf"), tl.float32); l_i = tl.zeros([BH], tl.float32)
    acc = tl.zeros([BH, DW], tl.float32)
    for n0 in range(k_start, k_start + L, BLOCK_N):
        page = tl.sum(tl.where(offs_p == n0 // PAGE, pages, 0), 0)
        if USE_TMA:
            r0 = page * PAGE + (n0 % PAGE)
            k = KD.load([r0, hg * DW]); v = VD.load([r0, hg * DW])
        else:
            row = page.to(tl.int64) * stride_kp + ((n0 % PAGE) + offs_n).to(tl.int64) * stride_ks + hg * DW
            k = tl.load(Kp + row[:, None] + offs_c[None, :]); v = tl.load(Vp + row[:, None] + offs_c[None, :])
        sc = tl.dot(q, tl.trans(k)) * sm_scale_log2                      # [BH, BLOCK_N]
        m_new = tl.maximum(m_i, tl.max(sc, 1))
        p = tl.exp2(sc - m_new[:, None])
        alpha = tl.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)            # [BH, DW], only diagonal blocks are used
        m_i = m_new
    o = acc / l_i[:, None]
    heads = hg * BH + offs_r
    if SPLITS == 1:
        tl.store(Out + b * stride_ob + heads[:, None] * stride_oh + (offs_c % D)[None, :], o.to(Out.dtype.element_ty), mask=diag)
    else:
        tl.store(MidO + b * stride_mb + heads[:, None] * stride_mh + sp * stride_ms + (offs_c % D)[None, :], o, mask=diag)
        tl.store(MidL + (b * stride_mb + heads * stride_mh) // D + sp, m_i + tl.log2(l_i))

class MultiStream:
    def __init__(self, bs, hq, hk, d, ctx, page, ns, block_n, splits, warps, stages, use_tma, dev):
        assert hk % ns == 0 and ctx % splits == 0 and (ctx // splits) % block_n == 0 and page % block_n == 0
        assert not use_tma or ns * d <= 256, "TMA box width is limited to 256 elements"
        self.c = dict(bs=bs, hq=hq, hk=hk, d=d, ctx=ctx, page=page, ns=ns, block_n=block_n, splits=splits, warps=warps, stages=stages, use_tma=use_tma)
        self.mid_o = torch.empty(bs, hq, splits, d, device=dev, dtype=torch.float32)
        self.mid_l = torch.empty(bs * hq * splits, device=dev, dtype=torch.float32)
        self.out = torch.empty(bs, hq, d, device=dev, dtype=torch.bfloat16)
        self.scale = (d ** -0.5) * 1.4426950408889634
        self.desc = None
    def __call__(self, q, kp, vp, pt):
        c = self.c; mo = self.mid_o
        if self.desc is None:
            from triton.tools.tensor_descriptor import TensorDescriptor
            triton.set_allocator(lambda size, align, stream: torch.empty(size, device=q.device, dtype=torch.int8))
            k2 = kp.view(-1, c["hk"] * c["d"]); v2 = vp.view(-1, c["hk"] * c["d"])
            w = min(256, c["ns"] * c["d"])
            self.desc = (TensorDescriptor(k2, k2.shape, k2.stride(), [c["block_n"], w]),
                         TensorDescriptor(v2, v2.shape, v2.stride(), [c["block_n"], w]))
        _stage1_ms[(c["bs"], c["hk"] // c["ns"], c["splits"])](
            q, kp, vp, pt, mo, self.mid_l, self.scale, q.stride(0), q.stride(1), kp.stride(0), kp.stride(1), pt.stride(0),
            mo.stride(0), mo.stride(1), mo.stride(2), self.out, self.out.stride(0), self.out.stride(1), self.desc[0], self.desc[1],
            CTX=c["ctx"], PAGE=c["page"], GQA=c["hq"] // c["hk"], D=c["d"], NS=c["ns"], BLOCK_N=c["block_n"], SPLITS=c["splits"],
            NPP2=max(2, triton.next_power_of_2(c["ctx"] // c["page"])), USE_TMA=c["use_tma"], num_warps=c["warps"], num_stages=c["stages"])
        if c["splits"] == 1: return self.out
        _stage2[(c["bs"], c["hq"])](mo, self.mid_l, self.out, mo.stride(0), mo.stride(1), mo.stride(2),
                                     self.out.stride(0), self.out.stride(1), D=c["d"], SPLITS=c["splits"],
                                     SP2=max(2, triton.next_power_of_2(c["splits"])), num_warps=4)
        return self.out

class SwapDecode:
    def __init__(self, bs, hq, hk, d, ctx, page, block_n, splits, warps, stages, swap, dev, pre_pt=1, use_tma=0, ws=0):
        self.c = dict(bs=bs, hq=hq, hk=hk, d=d, ctx=ctx, page=page, block_n=block_n, splits=splits, warps=warps, stages=stages, swap=swap, pre_pt=pre_pt, use_tma=use_tma, ws=ws)
        self.desc = None
        assert ctx % splits == 0 and (ctx // splits) % block_n == 0 and page % block_n == 0
        self.mid_o = torch.empty(bs, hq, splits, d, device=dev, dtype=torch.float32)   # MidL shares the (b, h) index space
        self.mid_l = torch.empty(bs * hq * splits, device=dev, dtype=torch.float32)
        self.out = torch.empty(bs, hq, d, device=dev, dtype=torch.bfloat16)
        self.scale = (d ** -0.5) * 1.4426950408889634
    def __call__(self, q, kp, vp, pt):
        c = self.c; mo = self.mid_o
        if self.desc is None:
            from triton.tools.tensor_descriptor import TensorDescriptor
            triton.set_allocator(lambda size, align, stream: torch.empty(size, device=q.device, dtype=torch.int8))
            k2 = kp.view(-1, c["hk"] * c["d"]); v2 = vp.view(-1, c["hk"] * c["d"])
            self.desc = (TensorDescriptor(k2, k2.shape, k2.stride(), [c["block_n"], c["d"]]),
                         TensorDescriptor(v2, v2.shape, v2.stride(), [c["block_n"], c["d"]]))
        # MidL index = (b*stride_mb + h*stride_mh)//D + s  with stride_mb = hq*splits*D, stride_mh = splits*D
        _stage1[(c["bs"], c["hk"], c["splits"])](
            q, kp, vp, pt, mo, self.mid_l, self.scale,
            q.stride(0), q.stride(1), kp.stride(0), kp.stride(1), kp.stride(2), pt.stride(0),
            mo.stride(0), mo.stride(1), mo.stride(2), self.out, self.out.stride(0), self.out.stride(1), self.desc[0], self.desc[1],
            CTX=c["ctx"], PAGE=c["page"], GQA=c["hq"] // c["hk"], D=c["d"], BH=16, BLOCK_N=c["block_n"], SPLITS=c["splits"],
            SWAP=c["swap"], PRE_PT=c["pre_pt"], USE_TMA=c["use_tma"], WS=c["ws"], NPP2=max(2, triton.next_power_of_2(c["ctx"] // c["page"])),
            num_warps=c["warps"], num_stages=c["stages"])
        if c["splits"] == 1 and not c["swap"]:
            return self.out
        _stage2[(c["bs"], c["hq"])](mo, self.mid_l, self.out, mo.stride(0), mo.stride(1), mo.stride(2),
                                     self.out.stride(0), self.out.stride(1), D=c["d"], SPLITS=c["splits"],
                                     SP2=max(2, triton.next_power_of_2(c["splits"])), num_warps=4)
        return self.out

def cname(c):
    if isinstance(c, str): return c
    return f"N{c[0]}_S{c[1]}_w{c[2]}_st{c[3]}_sw{c[4]}" + (f"_tma{c[5]}" if len(c) > 5 else "") + (f"_ws{c[6]}" if len(c) > 6 else "")

if __name__ == "__main__":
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
    BS, CTX, HQ, HK, D, P = int(os.environ.get("X3S_BS", "128")), 1536, 8 * int(os.environ.get("X3S_HK", "4")), int(os.environ.get("X3S_HK", "4")), 128, 256
    g = torch.Generator(device=dev); g.manual_seed(3)
    kc = torch.randn(BS * CTX + 8, 1, HK, D, device=dev, dtype=torch.bfloat16, generator=g); vc = torch.randn(kc.shape, device=dev, dtype=torch.bfloat16, generator=g)
    pt1 = torch.randperm(BS * CTX, device=dev, generator=g).to(torch.int32).view(BS, CTX)
    q = torch.randn(BS, 1, HQ, D, device=dev, dtype=torch.bfloat16, generator=g)
    sl = torch.full((BS,), CTX, device=dev, dtype=torch.int32)
    npp = CTX // P; gp_ = torch.Generator(device=dev); gp_.manual_seed(100 + P)
    perm = torch.randperm(BS * npp, device=dev, generator=gp_)
    kl = kc[pt1.view(-1).long()].view(BS * npp, P, HK, D); vl = vc[pt1.view(-1).long()].view(BS * npp, P, HK, D)
    kp = torch.empty_like(kl); vp = torch.empty_like(vl); kp[perm] = kl; vp[perm] = vl
    pt = perm.view(BS, npp).to(torch.int32).contiguous()
    del kl, vl
    q3 = q.view(BS, HQ, D)
    KVB = BS * CTX * HK * D * 2 * 2
    flush = torch.empty(256 << 20, dtype=torch.uint8, device=dev)
    from sgl_kernel.flash_attn import flash_attn_with_kvcache
    def fa3(m, page=1):
        if page == 1:
            return lambda: flash_attn_with_kvcache(q=q, k_cache=kc, v_cache=vc, page_table=pt1, cache_seqlens=sl, max_seqlen_q=1,
                                                   softmax_scale=D ** -0.5, causal=True, num_splits=1, sm_margin=m).view(BS, HQ, D)
        return lambda: flash_attn_with_kvcache(q=q, k_cache=kp, v_cache=vp, page_table=pt, cache_seqlens=sl, max_seqlen_q=1,
                                               softmax_scale=D ** -0.5, causal=True, num_splits=1, sm_margin=m).view(BS, HQ, D)
    def timed(fn, nsm, reps):
        s = gc_stream(nsm)
        with torch.cuda.stream(s):
            o = fn(); fn(); torch.cuda.synchronize(); ts = []
            for _ in range(reps):
                flush.zero_(); torch.cuda._sleep(2_000_000)
                e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
                e0.record(s); o = fn(); e1.record(s); torch.cuda.synchronize(); ts.append(e0.elapsed_time(e1) * 1e3)
        return statistics.median(ts), min(ts), max(ts), o
    def mk(c):
        if isinstance(c, str) and c.startswith("p"):
            from x3_v6py import V9
            cfg_, sp_, occ_ = (int(x) for x in c[1:].split("_")[:3])   # p<cfg>_<splits>_<CTAs per SM> -> vp9
            return lambda k=V9(BS, HQ, D, sp_, cfg_, dev, 0, occ_ * nsm): k(q3, kp, vp, pt, sl, D ** -0.5)
        if isinstance(c, str) and c.startswith("e"):
            from x3_v6py import V8
            cfg_, sp_ = (int(x) for x in c[1:].split("_")[:2])       # e<cfg>_<splits> -> vp8
            return lambda k=V8(BS, HQ, D, sp_, cfg_, dev): k(q3, kp, vp, pt, sl, D ** -0.5)
        if isinstance(c, str) and c.startswith("d"):
            from x3_v6py import V7
            f_ = [int(x) for x in c[1:].split("_")] + [0, 0]
            cfg_, sp_, fl_, occ_ = f_[:4]            # d<cfg>_<splits>[_<flags>_<CTAs per SM>] -> vp7
            return lambda k=V7(BS, HQ, D, sp_, cfg_, dev, fl_, occ_ * nsm): k(q3, kp, vp, pt, sl, D ** -0.5)
        if isinstance(c, str) and c.startswith("c"):
            from x3_v6py import V6
            f_ = [int(x) for x in c[1:].split("_")] + [0, 0]
            cfg_, sp_, fl_, occ_ = f_[:4]            # c<cfg>_<splits>[_<flags>_<CTAs per SM>]: persistent grid = occ x nsm
            return lambda k=V6(BS, HQ, D, sp_, cfg_, dev, fl_, occ_ * nsm): k(q3, kp, vp, pt, sl, D ** -0.5)
        if isinstance(c, str) and c.startswith("m"):
            ns, bn, sp_, w, st, tma = (int(x) for x in c[1:].split("_"))
            return lambda k=MultiStream(BS, HQ, HK, D, CTX, P, ns, bn, sp_, w, st, tma, dev): k(q3, kp, vp, pt)
        c = tuple(c); tma = c[5] if len(c) > 5 else 0; ws = c[6] if len(c) > 6 else 0
        return lambda k=SwapDecode(BS, HQ, HK, D, CTX, P, *c[:5], dev, use_tma=tma, ws=ws): k(q3, kp, vp, pt)
    if not a.ncu: ref = timed(fa3(0), NSM, 3)[3].float().clone()   # (no timing kernels in ncu runs: app replay needs a fixed kernel set)
    if a.ncu:
        for item in a.ncu.split(","):
            cs, nsm = item.split("|"); nsm = int(nsm)
            fn = fa3(0 if nsm >= NSM else NSM - nsm, 256) if cs == "fa3" else (mk(cs) if cs[0] in "mcdep" else mk(tuple(int(x) for x in cs.split("_"))))
            s = gc_stream(nsm)
            with torch.cuda.stream(s):
                fn(); torch.cuda.synchronize()
                torch.cuda.nvtx.range_push("x3s"); torch.cuda.nvtx.range_push(f"{cs}|{nsm}")
                fn(); torch.cuda.synchronize(); torch.cuda.nvtx.range_pop(); torch.cuda.nvtx.range_pop()
        print("x3s ncu done", flush=True); sys.exit(0)
    def rec(tag, fn, nsm, reps, extra=None):
        try:
            med, lo, hi, o = timed(fn, nsm, reps); o = o.float()
            r = dict(tag=tag, nsm=nsm, us=med, us_min=lo, us_max=hi, pct=KVB / med / 1e3 / 4591 * 100,
                     max_rel=float((o - ref).abs().max() / ref.abs().max()), nan=bool(torch.isnan(o).any()))
        except Exception as ex:
            r = dict(tag=tag, nsm=nsm, error=f"{type(ex).__name__}: {str(ex)[-600:]}")
        if extra: r.update(extra)
        print(json.dumps(r), flush=True)
        with open(os.path.join(a.out, "x3s.jsonl"), "a") as f: f.write(json.dumps(r) + "\n")
        return r
    for nsm in (40, 48, NSM):
        m = 0 if nsm >= NSM else NSM - nsm
        rec("fa3_p1", fa3(m, 1), nsm, a.reps); rec("fa3_p256", fa3(m, 256), nsm, a.reps)
        from sgl_kernel.flash_attn import get_scheduler_metadata
        md = get_scheduler_metadata(BS, 1, CTX, HQ, HK, D, sl, qkv_dtype=torch.bfloat16, page_size=P, causal=True, num_splits=1, sm_margin=m)
        rec("fa3_p256_meta", lambda: flash_attn_with_kvcache(q=q, k_cache=kp, v_cache=vp, page_table=pt, cache_seqlens=sl, max_seqlen_q=1,
                softmax_scale=D ** -0.5, causal=True, num_splits=1, sm_margin=m, scheduler_metadata=md).view(BS, HQ, D), nsm, a.reps)
    if os.environ.get("X3S_V6"):
        # v6: CUDA swap-AB mma.m16n8k16 kernel (x3_v6.so); v3 best configs in the same job as the reference
        space = [f"c{cfg}_1" for cfg in (1202, 1203, 1402, 1403, 11202)]
        if os.environ.get("X3S_V6_SPACE"): space = os.environ["X3S_V6_SPACE"].split()
        space += [(128, 1, 4, 2, 0, 1), (64, 1, 4, 2, 0, 1)]
    elif os.environ.get("X3S_V5"):
        # v5: multi-stream CTAs (NS kv heads per CTA, block-diagonal Q), TMA when NS*D <= 256
        space = [f"m{ns}_{bn}_{sp_}_{w}_{st}_{tma}" for ns in (2, 4) for bn in (32, 64, 128) for sp_ in (1, 2) for w in (4, 8)
                 for st in (2, 3, 4) for tma in (0, 1) if not (tma and ns * D > 256) and (CTX // sp_) % bn == 0]
        space += [(128, 1, 4, 2, 0, 1)]                 # v3 best, same job
    elif os.environ.get("X3S_V4"):
        # v4: TMA + Triton warp specialization (producer warps issue the K/V TMA ahead of the MMA warps)
        space = [c for c in itertools.product((64, 128), (1, 2), (4, 8), (2, 3, 4), (0,), (1,), (0, 1)) if (CTX // c[1]) % c[0] == 0]
    elif os.environ.get("X3S_V3"):
        # v3: TMA tensor-descriptor loads vs pointer loads, deeper pipelines
        space = [c for c in itertools.product((64, 128), (1, 2), (4, 8), (2, 3, 4, 5), (0,), (0, 1)) if (CTX // c[1]) % c[0] == 0]
    elif os.environ.get("X3S_V2"):
        # v2: preloaded page ids, direct write for 1 split; SWAP=0 only; deeper pipelines
        space = [c for c in itertools.product((64, 128), (1, 2, 3, 6), (4, 8), (2, 3, 4, 5, 6), (0,)) if (CTX // c[1]) % c[0] == 0]
    else:
        space = [c for c in itertools.product((32, 64, 128), (1, 2, 3, 4, 6, 8, 12), (4, 8), (2, 3, 4), (0, 1))
                 if (CTX // c[1]) % c[0] == 0]
    if os.environ.get("X3S_QUICK"): space = space[:int(os.environ["X3S_QUICK"])]
    best = {}
    for nsm in (40, 48, NSM):
        res = []
        for c in space:
            r = rec("swap", mk(c), nsm, 5, {"cfg": cname(c)})
            if "us" in r and not r["nan"] and r["max_rel"] < 2e-2: res.append((r["us"], c))
        res.sort(key=lambda x: x[0]); best[nsm] = [c for _, c in res[:3]]
        for c in best[nsm]: rec("swap_best", mk(c), nsm, a.reps, {"cfg": cname(c)})
    json.dump({str(k): [c if isinstance(c, str) else list(c) for c in v] for k, v in best.items()}, open(os.path.join(a.out, "x3s_best.json"), "w"))
    print("x3s done", flush=True)
