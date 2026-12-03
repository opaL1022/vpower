"""yld_slice.py -- Tally-type kernel slicing of the persistent prefill FA3 vs bounded yield Y (2026-12-04), attention only.
Pre-registration: pd/MEASURE.md "只切時間：Tally 型 prefill kernel 切片 vs 有界讓路 Y".
Copied from yld_bench.py (job 893717; that file is not modified). Added:
  S<N>  stock FA3 prefill split along the query dimension into N sequential calls (rows [j*n/N, (j+1)*n/N), cache_seqlens
        c + (j+1)*n/N, causal = bottom-right aligned, so every row sees exactly the keys it sees in the unsliced call;
        num_splits=1; output written into row views of the same out tensor). All N calls are in one CUDA graph on the
        prefill stream, so between two slices the high-priority decode stream gets the freed SMs first. n/N is a multiple
        of 128 (the FA3 hdim128 query tile). Must be bitwise equal to the stock call (checked in --check and every 16th call).
  clk   decode "victim" = 1-warp clock64/%globaltimer kernel (yld_k.cu yk_clk): in-burst SM MHz per prefill kind, and the
        reaction latency of a tiny kernel.
  solo prefill arms are longer (YS_SOLO_SECS, default 1.5 s) and interleaved in random order per rep (noise floor).
  wall budget YS_BUDGET_S. Results -> ys.jsonl. Original yld_bench.py doc follows.
--- yld_bench.py -- direction 1 (bounded yield of the persistent prefill FA3) feasibility microbench, attention only.
No model: random bf16 tensors in the Qwen3-30B-A3B attention shape (32 q / 4 kv heads, d 128, page_size 1).
  decode  : stock sgl_kernel FA3 (flash_attn_with_kvcache), bs x ctx, scattered pages, on a HIGH-priority stream.
  prefill : one request, chunk n on top of context c (varlen q, causal, contiguous pages), on a priority-0 stream,
            back-to-back (<= 2 calls queued). Every prefill call is one CUDA graph replay captured on the stream it
            is replayed on (graphs keep the CPU out of the way; partitions are honoured because of where they are
            captured, see MEASURE "不同步並行").
  prefill kinds:
    stock m<k>  stock FA3, sm_margin=k (persistent grid 132-k)
    Y           vp_Y.so (apply_yld.py VP_YIELD=1): [ctr:=0] main [wait flag==0] cont [wait flag==0; ign:=1] final [ign:=0]
                (cont/final resume from the same tile counter; final ignores the flag so no tile can be left behind)
    Ymain       vp_Y.so main call only, flag never set (the per-claim check + counter, without continuation launches)
    NP          vp_NP.so (VP_NP=1): non-persistent prefill (grid = tiles), relies on the HW block scheduler + priority
    gc<K>       green contexts: decode on K SMs (FA3 decode sm_margin 132-K), prefill stock on 132-K SMs (sm_margin K)
  decode calls are host-paced: after the previous call has finished, wait U(GAP_LO, GAP_HI) us of host time, then
  issue on the decode stream:  [flag:=1] ev0 probe evp FA3-decode ev1 [flag:=0]   (flag only matters for Y)
    lat   = ev1 - ev0    (submit-to-complete on the GPU; the stream is idle when ev0 is recorded)
    react = evp - ev0    (time until the first SM is free for the decode stream + a 1-CTA probe kernel)
  prefill: events around each call; per-call time = span of the steady window / calls (stream kept busy), and the
  gap between calls (queue-ahead check).
  correctness: every 16th prefill call writes a NaN-filled side buffer that is compared bitwise with the stock output
  after the arm (Y / NP must be bitwise equal to stock: same tiles, same math).
usage: python yld_bench.py --out DIR --lib {stock|PATH/vp_Y.so|PATH/vp_NP.so} --kind {Y|NP|stock} [--check]
env: YB_P="0:2048,4096:2048,16384:2048" YB_D="32:2048,128:2048,128:8192" YB_NDEC=400 YB_REPS=3 YB_ARMS=...
"""
import argparse, ctypes, json, os, random, statistics, subprocess, sys, threading, time, types
import torch
from torch.cuda.streams import ExternalStream

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True); ap.add_argument("--lib", default="stock"); ap.add_argument("--kind", default="stock")
ap.add_argument("--check", action="store_true")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
dev = torch.device("cuda"); NSM = torch.cuda.get_device_properties(0).multi_processor_count
here = os.path.dirname(os.path.abspath(__file__))
yk = ctypes.CDLL(os.environ.get("YK_LIB", os.path.join(here, "yld_k.so")))
for f in ("yk_write", "yk_wait_eq", "yk_probe"):
    getattr(yk, f).restype = ctypes.c_int
def sp(s): return ctypes.c_void_p(s.cuda_stream)

from sgl_kernel.flash_attn import flash_attn_with_kvcache as fa_stock
fa_vp = None; ctrl = None
if a.lib != "stock":
    torch.ops.load_library(a.lib)
    import sgl_kernel
    src = open(os.path.join(os.path.dirname(sgl_kernel.__file__), "flash_attn.py")).read()
    src = src.replace("torch.ops.sgl_kernel.", "torch.ops.sgl_kernel_vp.").replace("from sgl_kernel import flash_ops", "pass")
    mod = types.ModuleType("vp_flash_attn"); exec(compile(src, "vp_flash_attn.py", "exec"), mod.__dict__)
    fa_vp = mod.flash_attn_with_kvcache
    if a.kind == "Y":
        L = ctypes.CDLL(a.lib); L.vp_yield_ctrl_ptr.restype = ctypes.c_void_p
        cp = L.vp_yield_ctrl_ptr(); assert cp, "vp_yield_ctrl_ptr returned NULL"
        CTRL = int(cp); FLAG, CTR, EXITS, IGN = CTRL, CTRL + 4, CTRL + 8, CTRL + 12
        print(f"vp_yield_ctrl at {CTRL:#x}", flush=True)
if a.kind != "Y":
    flagbuf = torch.zeros(8, dtype=torch.int32, device=dev); FLAG = flagbuf.data_ptr(); CTR = EXITS = IGN = None

def read_ctrl():
    if a.kind != "Y": return None
    torch.cuda.synchronize()
    t = torch.empty(8, dtype=torch.int32, device=dev)
    yk_copy(t.data_ptr(), CTRL, 32)   # device words of vp_yield_ctrl -> tensor
    return t.cpu().tolist()
def yk_copy(dst, src, nbytes):
    cu = ctypes.CDLL("libcuda.so.1"); cu.cuMemcpyDtoD_v2.restype = ctypes.c_int
    rc = cu.cuMemcpyDtoD_v2(ctypes.c_ulonglong(dst), ctypes.c_ulonglong(src), ctypes.c_size_t(nbytes)); assert rc == 0, rc

HQ, HK, D = 32, 4, 128
SLICES = [int(x) for x in os.environ.get("YS_SLICES", "2,4,8").split(",")]
SCALE = D ** -0.5
gen = torch.Generator(device=dev); gen.manual_seed(7)

# ---------------- green-context streams (vp_gc.so, 8-SM groups) ----------------
gclib = None; GCS = {}
def gc_pair(k_dec):
    """decode stream on the first k_dec SMs (8-SM groups), prefill stream on the rest"""
    global gclib
    if k_dec in GCS: return GCS[k_dec]
    if gclib is None: gclib = ctypes.CDLL(os.environ.get("VP_GC_LIB", "vp_gc.so"))
    g = k_dec // 8
    for ng in (15, 16, 17):
        gd = list(range(g)); gp = list(range(g, ng + 1))
        A = (ctypes.c_int * len(gp))(*gp); B = (ctypes.c_int * len(gd))(*gd)
        out = (ctypes.c_ulonglong * 2)(); sms = (ctypes.c_int * 2)()
        if gclib.vp_gc_streams(A, len(gp), B, len(gd), out, sms) == 0: break
    assert int(sms[1]) == k_dec, (k_dec, sms[0], sms[1])
    GCS[k_dec] = (ExternalStream(stream_ptr=out[1], device=dev), ExternalStream(stream_ptr=out[0], device=dev), int(sms[1]), int(sms[0]))
    print(f"green: decode {sms[1]} SM, prefill {sms[0]} SM", flush=True)
    return GCS[k_dec]

S_DEC = torch.cuda.Stream(priority=-1); S_PRE = torch.cuda.Stream(priority=0)

# ---------------- inputs ----------------
class Pre:
    def __init__(s, c, n):
        s.c, s.n = c, n; P = c + n + 8
        s.kc = torch.randn(P, 1, HK, D, device=dev, dtype=torch.bfloat16, generator=gen)
        s.vc = torch.randn(P, 1, HK, D, device=dev, dtype=torch.bfloat16, generator=gen)
        s.q = torch.randn(n, HQ, D, device=dev, dtype=torch.bfloat16, generator=gen)
        s.pt = torch.arange(c + n, device=dev, dtype=torch.int32).view(1, c + n)
        s.sl = torch.tensor([c + n], device=dev, dtype=torch.int32)
        s.cuq = torch.tensor([0, n], device=dev, dtype=torch.int32)
        s.sl_tab = {}
        for N in SLICES:
            m = n // N; assert m * N == n and m % 128 == 0, (n, N)
            s.sl_tab[N] = (m, torch.tensor([0, m], device=dev, dtype=torch.int32),
                           [torch.tensor([c + (j + 1) * m], device=dev, dtype=torch.int32) for j in range(N)])
    def call_slices(s, N, out):
        m, cq, sls = s.sl_tab[N]
        for j in range(N):
            r = fa_stock(q=s.q[j * m:(j + 1) * m], k_cache=s.kc, v_cache=s.vc, page_table=s.pt, cache_seqlens=sls[j], cu_seqlens_q=cq,
                         max_seqlen_q=m, softmax_scale=SCALE, causal=True, num_splits=1, out=out[j * m:(j + 1) * m])
    def call(s, fa, margin, out=None):
        r = fa(q=s.q, k_cache=s.kc, v_cache=s.vc, page_table=s.pt, cache_seqlens=s.sl, cu_seqlens_q=s.cuq, max_seqlen_q=s.n,
               softmax_scale=SCALE, causal=True, sm_margin=margin, out=out)
        return r[0] if isinstance(r, (tuple, list)) else r

class Dec:
    def __init__(s, bs, L):
        s.bs, s.L = bs, L
        s.kc = torch.randn(bs * L + 8, 1, HK, D, device=dev, dtype=torch.bfloat16, generator=gen)
        s.vc = torch.randn(bs * L + 8, 1, HK, D, device=dev, dtype=torch.bfloat16, generator=gen)
        s.pt = torch.randperm(bs * L, device=dev, generator=gen).to(torch.int32).view(bs, L)
        s.q = torch.randn(bs, 1, HQ, D, device=dev, dtype=torch.bfloat16, generator=gen)
        s.sl = torch.full((bs,), L, device=dev, dtype=torch.int32)
    def call(s, margin=0):
        r = fa_stock(q=s.q, k_cache=s.kc, v_cache=s.vc, page_table=s.pt, cache_seqlens=s.sl, max_seqlen_q=1,
                     softmax_scale=SCALE, causal=True, sm_margin=margin)
        return r[0] if isinstance(r, (tuple, list)) else r

CLK_IT = int(os.environ.get("YS_CLK_IT", "5000"))
clk_buf = torch.zeros(2 * 65536 + 8, dtype=torch.int64, device=dev)
class ClkDec:
    """decode 'victim' = 1-warp clock64 / %globaltimer kernel; per-call (ns, cycles) in clk_buf"""
    def __init__(s): s.i = 0
    def call(s, margin=0):
        yk.yk_clk(sp(torch.cuda.current_stream()), CLK_IT, ctypes.c_void_p(clk_buf.data_ptr()), s.i % 65536); s.i += 1
PCFG = [tuple(int(x) for x in t.split(":")) for t in os.environ.get("YB_P", "0:2048,4096:2048,16384:2048").split(",")]
DCFG = [tuple(int(x) for x in t.split(":")) for t in os.environ.get("YB_D", "32:2048,128:2048,128:8192").split(",")]
PRES = {pc: Pre(*pc) for pc in PCFG}
DECS = {dc: Dec(*dc) for dc in DCFG}
if os.environ.get("YS_CLK", "1") == "1":
    DECS["clk"] = ClkDec(); DCFG = DCFG + ["clk"]
REF = {pc: PRES[pc].call(fa_stock, 0).clone() for pc in PCFG}; torch.cuda.synchronize()
probe_buf = torch.zeros(2 * 65536, dtype=torch.int64, device=dev)

def group_ops(kind, pre, margin, out, stream):
    """enqueue one prefill call of `kind` on `stream` (also used under graph capture)"""
    s = sp(stream)
    if kind == "Y":
        assert yk.yk_write(s, ctypes.c_void_p(CTR), 0) == 0
        pre.call(fa_vp, 0, out)
        assert yk.yk_wait_eq(s, ctypes.c_void_p(FLAG), 0) == 0
        pre.call(fa_vp, 0, out)
        assert yk.yk_wait_eq(s, ctypes.c_void_p(FLAG), 0) == 0
        assert yk.yk_write(s, ctypes.c_void_p(IGN), 1) == 0
        pre.call(fa_vp, 0, out)
        assert yk.yk_write(s, ctypes.c_void_p(IGN), 0) == 0
    elif kind == "Ymain":
        assert yk.yk_write(s, ctypes.c_void_p(CTR), 0) == 0
        pre.call(fa_vp, 0, out)
    elif kind == "NP":
        pre.call(fa_vp, 0, out)
    elif kind == "S":
        pre.call_slices(margin, out)
    else:  # stock
        pre.call(fa_stock, margin, out)

GRAPHS = {}
def prefill_graph(kind, pc, margin, stream, out):
    key = (kind, pc, margin, stream.cuda_stream, out.data_ptr())
    if key in GRAPHS: return GRAPHS[key]
    pre = PRES[pc]
    with torch.cuda.stream(stream):
        for _ in range(2): group_ops(kind, pre, margin, out, stream)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph(); pool = torch.cuda.graph_pool_handle()
        with torch.cuda.graph(g, pool=pool, stream=stream):
            group_ops(kind, pre, margin, out, stream)
        torch.cuda.synchronize(); g.replay(); torch.cuda.synchronize()
    GRAPHS[key] = g
    return g

def sampler(stop, rows):
    p = subprocess.Popen(["nvidia-smi", "-i", os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0],
                          "--query-gpu=power.draw,clocks.sm,clocks_event_reasons.active", "--format=csv,noheader,nounits", "-lms", "100"],
                         stdout=subprocess.PIPE, text=True)
    for line in p.stdout:
        rows.append((time.time(), line.strip()))
        if stop.is_set(): break
    p.terminate()

NDEC = int(os.environ.get("YB_NDEC", "400")); GAP_LO, GAP_HI = float(os.environ.get("YB_GAP_LO", "100")), float(os.environ.get("YB_GAP_HI", "500"))
def q(xs, p):
    xs = sorted(xs); return xs[min(len(xs) - 1, int(p * (len(xs) - 1) + 0.5))]

def run_arm(label, kind, pc, dc, margin=0, gck=0, with_dec=True, with_pre=True, ndec=None, pre_secs=1.0):
    ndec = ndec or NDEC
    if gck:
        sD, sP, nd, npf = gc_pair(gck); dmargin = NSM - nd; pmargin = NSM - npf
    else:
        sD, sP = S_DEC, S_PRE; dmargin = 0; pmargin = margin
    pre = PRES[pc] if pc else None; dec = DECS[dc] if dc else None
    outs = [torch.empty(pre.n, HQ, D, device=dev, dtype=torch.bfloat16) for _ in range(2)] if pre else []
    side = torch.empty(pre.n, HQ, D, device=dev, dtype=torch.bfloat16) if pre else None
    if with_pre:
        g_main = [prefill_graph(kind, pc, pmargin, sP, o) for o in outs]
        g_side = prefill_graph(kind, pc, pmargin, sP, side)
    if with_dec:   # warm the decode call on its stream
        with torch.cuda.stream(sD):
            dec.call(dmargin); torch.cuda.synchronize()
    ex0 = read_ctrl()
    stop = threading.Event(); rows = []
    th = threading.Thread(target=sampler, args=(stop, rows), daemon=True); th.start(); time.sleep(0.3)
    pev = []; dev_ev = []; checks = []; npre = 0
    rnd = random.Random(hash((label, pc, str(dc))) & 0xffff)
    t_start = time.time(); next_dec = time.perf_counter() + 0.002; last_d = None
    target_end = t_start + (pre_secs if not with_dec else 1e9)
    i_dec = 0
    while True:
        now = time.perf_counter()
        if with_dec:
            if i_dec >= ndec: break
        elif time.time() > target_end: break
        busy = True
        if with_pre:
            pend = sum(1 for (_, b, _) in pev[-4:] if not b.query())
            if pend < 2:
                e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
                chk = (npre % 16 == 15)
                with torch.cuda.stream(sP):
                    if chk: side.fill_(float("nan"))
                    e0.record(sP); (g_side if chk else g_main[npre % 2]).replay(); e1.record(sP)
                    if chk:
                        c = torch.empty_like(side); c.copy_(side); checks.append(c)
                pev.append((e0, e1, chk)); npre += 1; busy = False
        if with_dec and next_dec is not None and now >= next_dec and (last_d is None or last_d.query()):
            e0 = torch.cuda.Event(enable_timing=True); ep = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
            with torch.cuda.stream(sD):
                s = sp(sD)
                assert yk.yk_write(s, ctypes.c_void_p(FLAG), 1) == 0
                e0.record(sD); yk.yk_probe(s, ctypes.c_void_p(probe_buf.data_ptr()), i_dec % 65536); ep.record(sD)
                dec.call(dmargin); e1.record(sD)
                assert yk.yk_write(s, ctypes.c_void_p(FLAG), 0) == 0
            dev_ev.append((e0, ep, e1)); last_d = e1; i_dec += 1
            next_dec = None; busy = False
        if with_dec and next_dec is None and last_d.query():
            next_dec = time.perf_counter() + rnd.uniform(GAP_LO, GAP_HI) * 1e-6
        if busy: time.sleep(0.00005)
    torch.cuda.synchronize(); t_end = time.time(); stop.set(); th.join(timeout=3)
    ex1 = read_ctrl()
    w = [r for (t, r) in rows if t_start <= t <= t_end]
    pw = [float(r.split(",")[0]) for r in w if r]; ck = [float(r.split(",")[1]) for r in w if r]
    res = dict(label=label, kind=kind, pc=list(pc) if pc else None, dc=(dc if dc == "clk" else list(dc)) if dc else None, margin=margin, gck=gck,
               power_W=statistics.mean(pw) if pw else None, sm_MHz=statistics.median(ck) if ck else None,
               sm_MHz_min=min(ck) if ck else None)
    if with_dec:
        lat = [x.elapsed_time(z) * 1e3 for (x, y, z) in dev_ev[5:]]; rea = [x.elapsed_time(y) * 1e3 for (x, y, z) in dev_ev[5:]]
        res.update(n_dec=len(lat), lat_p50=q(lat, .5), lat_p90=q(lat, .9), lat_p99=q(lat, .99), lat_mean=statistics.mean(lat),
                   lat_max=max(lat), react_p50=q(rea, .5), react_p90=q(rea, .9), react_p99=q(rea, .99), react_max=max(rea))
        res["lat_raw"] = [round(v, 1) for v in lat]; res["react_raw"] = [round(v, 1) for v in rea]
        if dc == "clk":
            n_ = len(dev_ev); cb = clk_buf[:2 * 65536].view(-1, 2).cpu().tolist()
            idx = [(dec.i - n_ + k) % 65536 for k in range(5, n_)]
            mhz = [cb[k][1] / cb[k][0] * 1e3 for k in idx if cb[k][0] > 0]
            res.update(clk_MHz_p50=q(mhz, .5) if mhz else None, clk_MHz_p10=q(mhz, .1) if mhz else None)
    if with_pre:
        pe = pev[3:-1] if len(pev) > 6 else pev
        per = [x.elapsed_time(y) * 1e3 for (x, y, _) in pe]
        gaps = [pe[k][1].elapsed_time(pe[k + 1][0]) * 1e3 for k in range(len(pe) - 1)]
        span = pe[0][0].elapsed_time(pe[-1][1]) * 1e3
        res.update(n_pre=len(pe), pre_call_p50=q(per, .5), pre_span_per_call=span / len(pe), pre_gap_p50=q(gaps, .5) if gaps else None,
                   pre_gap_mean=statistics.mean(gaps) if gaps else None)
        bad = 0
        for c in checks:
            if not torch.equal(c, REF[pc]): bad += 1
        res.update(n_checked=len(checks), n_bad=bad)
    if ex0 is not None:
        res.update(yield_exits=ex1[2] - ex0[2], ctr_end=ex1[1], ign_end=ex1[3], flag_end=ex1[0])
    return res

def emit(r):
    slim = {k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items() if k not in ("lat_raw", "react_raw")}
    print("arm " + json.dumps(slim), flush=True)
    with open(os.path.join(a.out, "ys.jsonl"), "a") as f: f.write(json.dumps(r) + "\n")

# ---------------- correctness / mechanism check ----------------
if a.check:
    rows = []
    for pc in PCFG:
        pre = PRES[pc]
        o_st = pre.call(fa_stock, 0); torch.cuda.synchronize()
        r = dict(pc=pc, stock_vs_ref=bool(torch.equal(o_st, REF[pc])))
        if fa_vp is not None:
            o = torch.full_like(o_st, float("nan"))
            with torch.cuda.stream(S_PRE):
                group_ops("Ymain" if a.kind == "Y" else "NP", pre, 0, o, S_PRE)
            torch.cuda.synchronize()
            r["vp_vs_ref_bitwise"] = bool(torch.equal(o, REF[pc]))
            r["vp_max_abs"] = float((o.float() - REF[pc].float()).abs().max())
        for N in SLICES:
            o = torch.full_like(o_st, float("nan"))
            with torch.cuda.stream(S_PRE):
                group_ops("S", pre, N, o, S_PRE)
            torch.cuda.synchronize()
            r[f"S{N}_bitwise"] = bool(torch.equal(o, REF[pc])); r[f"S{N}_max_abs"] = float((o.float() - REF[pc].float()).abs().max())
            g = prefill_graph("S", pc, N, S_PRE, o); o.fill_(float("nan")); torch.cuda.synchronize()
            with torch.cuda.stream(S_PRE): g.replay()
            torch.cuda.synchronize(); r[f"S{N}_graph_bitwise"] = bool(torch.equal(o, REF[pc]))
        # stock vs fp32 math reference on a slice of heads (sanity of the input wiring)
        qf = pre.q.float().transpose(0, 1)[:4]                              # 4 q heads -> kv head 0
        kf = pre.kc[:pre.c + pre.n, 0, 0].float(); vf = pre.vc[:pre.c + pre.n, 0, 0].float()
        s_ = qf @ kf.T * SCALE
        mask = torch.arange(pre.c + pre.n, device=dev)[None, :] > (torch.arange(pre.n, device=dev)[:, None] + pre.c)
        s_ = s_.masked_fill(mask[None], float("-inf")); ref = torch.softmax(s_, -1) @ vf
        r["stock_vs_fp32_maxabs"] = float((REF[pc].float().transpose(0, 1)[:4] - ref).abs().max())
        rows.append(r); print("check " + json.dumps(r), flush=True)
    if a.kind == "Y":
        # forced yields: decode stream sets the flag, spins ~T us on 1 CTA, clears it; prefill group runs concurrently
        nbad = 0; ntr = 0; ex0 = read_ctrl()
        for pc in PCFG:
            pre = PRES[pc]
            for t in range(12):
                o = torch.full((pre.n, HQ, D), float("nan"), device=dev, dtype=torch.bfloat16)
                torch.cuda.synchronize()
                with torch.cuda.stream(S_PRE):
                    group_ops("Y", pre, 0, o, S_PRE)
                time.sleep(t * 20e-6)
                with torch.cuda.stream(S_DEC):
                    s = sp(S_DEC); yk.yk_write(s, ctypes.c_void_p(FLAG), 1); torch.cuda._sleep(200_000); yk.yk_write(s, ctypes.c_void_p(FLAG), 0)
                torch.cuda.synchronize(); ntr += 1
                if not torch.equal(o, REF[pc]): nbad += 1
        ex1 = read_ctrl()
        r = dict(forced_trials=ntr, forced_bad=nbad, yield_exits=ex1[2] - ex0[2], ctrl=ex1)
        print("check " + json.dumps(r), flush=True)
        # graph-captured group, same test
        nbad = 0; ex0 = read_ctrl()
        for pc in PCFG:
            o = torch.empty(PRES[pc].n, HQ, D, device=dev, dtype=torch.bfloat16)
            g = prefill_graph("Y", pc, 0, S_PRE, o)
            for t in range(12):
                o.fill_(float("nan")); torch.cuda.synchronize()
                with torch.cuda.stream(S_PRE): g.replay()
                time.sleep(t * 20e-6)
                with torch.cuda.stream(S_DEC):
                    s = sp(S_DEC); yk.yk_write(s, ctypes.c_void_p(FLAG), 1); torch.cuda._sleep(200_000); yk.yk_write(s, ctypes.c_void_p(FLAG), 0)
                torch.cuda.synchronize()
                if not torch.equal(o, REF[pc]): nbad += 1
        ex1 = read_ctrl()
        print("check " + json.dumps(dict(graph_forced_bad=nbad, yield_exits=ex1[2] - ex0[2], ctrl=ex1)), flush=True)
    print("yb check done", flush=True); sys.exit(0)

# ---------------- bench ----------------
REPS = int(os.environ.get("YB_REPS", "3"))
SL = ",".join(f"S:{N}" for N in SLICES)
PKINDS = os.environ.get("YB_ARMS", "stock:0,Y:0," + SL if a.kind == "Y" else "stock:0," + SL).split(",")
SOLO_P = os.environ.get("YB_SOLO_P", "stock:0,Y:0,Ymain:0," + SL if a.kind == "Y" else "stock:0," + SL).split(",")
SOLO_SECS = float(os.environ.get("YS_SOLO_SECS", "1.5")); BUDGET = float(os.environ.get("YS_BUDGET_S", "420")); T0 = time.time(); NSKIP = 0
def over():
    global NSKIP
    if time.time() - T0 > BUDGET: NSKIP += 1; return True
    return False
for rep in range(REPS):
    print(f"== rep {rep} {time.strftime('%T')} ({time.time() - T0:.0f} s)", flush=True)
    for dc in DCFG:
        if over(): continue
        emit(dict(run_arm("solo_D", "stock", None, dc, with_pre=False), rep=rep))
        for gk in [int(x.split(":")[1]) for x in PKINDS if x.startswith("gc:")]:
            emit(dict(run_arm(f"solo_D_gc{gk}", "stock", None, dc, gck=gk, with_pre=False), rep=rep))
    for pc in PCFG:
        sorder = SOLO_P[:]; random.Random(rep * 37 + hash(pc) % 89).shuffle(sorder)
        for pk in sorder:
            if over(): continue
            k, m = pk.split(":"); m = int(m)
            if k == "gc": emit(dict(run_arm(f"solo_P_gc{m}", "stock", pc, None, gck=m, with_dec=False), rep=rep))
            else: emit(dict(run_arm(f"solo_P_{k}{m}", k, pc, None, margin=m, with_dec=False, pre_secs=SOLO_SECS), rep=rep))
        for dc in DCFG:
            order = PKINDS[:]; random.Random(rep * 100 + hash(pc) % 97).shuffle(order)
            for pk in order:
                if over(): continue
                k, m = pk.split(":"); m = int(m)
                if k == "gc": emit(dict(run_arm(f"PD_gc{m}", "stock", pc, dc, gck=m), rep=rep))
                else: emit(dict(run_arm(f"PD_{k}{m}", k, pc, dc, margin=m), rep=rep))
print(f"ys done ({time.time() - T0:.0f} s), skipped {NSKIP} arms (budget {BUDGET:.0f} s)", flush=True)
