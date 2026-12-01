"""yld_lat.py -- decode-side interference tolerance under SM partitioning vs bytes in flight (2026-12-01).
Question: with decode on a 40-SM green context and prefill on the other 92 SM, are decode kernels slowed by prefill
because they are latency-bound (few bytes in flight per SM) and prefill traffic raises memory latency?

Victims (decode partition, one call at a time, each call bracketed by %globaltimer probes on the decode stream):
  part A  spin            register-only FMA chain (clock / SM-isolation control)
          chase1, chase32 pointer chase over a 512 MB single-cycle permutation, 1 or 32 lanes (ns per dependent load)
          s<B>x<U>        plain 16-B streamer over 256 MB, B blocks/SM x 256 threads, U loads in flight per thread
                          (bytes in flight per SM = B*256*U*16): s1x1 s1x4 s2x4 s4x4 s8x4 s2x16
  part B  v6_<bs>         v6 decode attention (pyhook41 defaults cfg 1402, flags 1, splits 1), page 256, ctx 2048
          fa3d_128        FA3 decode, same page-256 pool, sm_margin = NSM - ND
          moe_<bs>        Triton fused_moe fp8 w8a8 block 128 (Qwen3-30B-A3B shapes), real top-8 dump
          dg_<M>          DeepGEMM fp8 qkv GEMM [M x 2048] x [5120 x 2048]^T, set_num_sms(ND), rotates 16 weight copies
Loads (prefill partition, each captured as a CUDA graph of ~8 ms, replayed back-to-back for ON_MS, then OFF_MS idle):
  none | pmoe (fused_moe M=2048, own 600 MB weights) | fa3p (FA3 prefill c4096+n2048) | gemm (bf16 2048x2048x6144)
  | pstr (16-B streamer on 92 SM, 2 blocks/SM x U4, 1 GB buffer)
A decode call counts as "on" if its probe interval lies fully inside a burst's probe interval (GPU clock), "off" if it
lies fully outside every burst. Alone reference = the same victim with load none in the same rep.
Power control: duty ON_MS/OFF_MS (default 60/40). A pilot (spin alone + spin under each load) runs first; if any
pilot arm shows SW power cap (reasons & 0x4) or spin on/alone > 1.03, the duty switches once to 40/60 (pre-registered).
nvidia-smi power / SM clock / reasons sampled every 100 ms for the whole run.
usage: python yld_lat.py --out DIR      (env: YK_LIB, VP_GC_LIB, VP_V6_LIB, YT_SECS, YT_REPS, YT_BUDGET_S, YT_PARTS)
"""
import argparse, ctypes, json, os, random, statistics, subprocess, sys, threading, time
import torch
from torch.cuda.streams import ExternalStream
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
T_START = time.time(); BUDGET = float(os.environ.get("YT_BUDGET_S", "420"))
dev = torch.device("cuda"); NSM = torch.cuda.get_device_properties(0).multi_processor_count
yk = ctypes.CDLL(os.environ["YK_LIB"])
gclib = ctypes.CDLL(os.environ.get("VP_GC_LIB", "vp_gc.so"))
KD = int(os.environ.get("YT_KDEC", "40")); g = KD // 8
for ng in (15, 16, 17):
    gd = list(range(g)); gp = list(range(g, ng + 1))
    A_ = (ctypes.c_int * len(gp))(*gp); B_ = (ctypes.c_int * len(gd))(*gd)
    out = (ctypes.c_ulonglong * 2)(); sms = (ctypes.c_int * 2)()
    if gclib.vp_gc_streams(A_, len(gp), B_, len(gd), out, sms) == 0: break
S_D = ExternalStream(stream_ptr=out[1], device=dev); S_P = ExternalStream(stream_ptr=out[0], device=dev)
ND, NP = int(sms[1]), int(sms[0]); print(f"green: decode {ND} SM, prefill {NP} SM", flush=True)
def sp(s): return ctypes.c_void_p(s.cuda_stream)
def vp(t): return ctypes.c_void_p(t.data_ptr())
sink = torch.zeros(64, dtype=torch.int32, device=dev); fsink = torch.zeros(4096, dtype=torch.float32, device=dev)
gen = torch.Generator(device=dev); gen.manual_seed(7)
LOG = open(os.path.join(a.out, "ylat.jsonl"), "a")
def emit(d):
    print("arm " + json.dumps(d), flush=True); LOG.write(json.dumps(d) + "\n"); LOG.flush()

# ---------------- nvidia-smi sampler (whole run)
SMI = []
def sampler():
    p = subprocess.Popen(["nvidia-smi", "-i", os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0],
                          "--query-gpu=power.draw,clocks.sm,clocks_event_reasons.active", "--format=csv,noheader,nounits", "-lms", "100"],
                         stdout=subprocess.PIPE, text=True)
    for line in p.stdout: SMI.append((time.time(), line.strip()))
threading.Thread(target=sampler, daemon=True).start()
def smi_window(t0, t1):
    w = [r for (t, r) in SMI if t0 <= t <= t1 and r]
    pw, ck, rs = [], [], set()
    for r in w:
        try:
            x = [v.strip() for v in r.split(",")]; pw.append(float(x[0])); ck.append(float(x[1])); rs.add(x[2])
        except Exception: pass
    cap = any((int(v, 16) & 0x4) for v in rs if v.startswith("0x"))
    return dict(smi_MHz=statistics.median(ck) if ck else None, smi_MHz_min=min(ck) if ck else None,
                power_W=round(statistics.mean(pw), 1) if pw else None, power_max_W=max(pw) if pw else None,
                reasons="|".join(sorted(rs)), cap=cap, n_smi=len(w))

# ---------------- probes
MAXS = 40000
pb_d = torch.zeros(4 * MAXS + 8, dtype=torch.int64, device=dev)     # 2 probes per decode call, 2 int64 per probe
pb_p = torch.zeros(4 * 4096, dtype=torch.int64, device=dev)
cbuf = torch.zeros(2 * MAXS + 8, dtype=torch.int64, device=dev)
def probe(s, buf, idx): yk.yk_probe(sp(s), vp(buf), idx)

# ---------------- part A victims
SB = 256 << 20; sbuf = torch.empty(SB, dtype=torch.uint8, device=dev).fill_(3)
NCH = 64 << 20                                                         # 64 M int64 = 512 MB
perm = torch.randperm(NCH, device=dev, generator=gen); nxt = torch.empty_like(perm); nxt[perm] = perm.roll(-1); del perm
HOPS = int(os.environ.get("YT_HOPS", "4000"))
CHC = [0]
def chase_seed():   # run-global call counter -> every chase call starts at a different node (job 2 fix)
    CHC[0] += 1; return CHC[0]
SPIN_IT = [20000]
VICT = {}   # name -> (fn(sample_idx) launched on S_D under torch.cuda.stream(S_D), bytes or None, part)
VICT["spin"] = (lambda i: yk.yk_spin(sp(S_D), ND, SPIN_IT[0], vp(fsink)), None, "A")
for ln in (1, 32):
    VICT[f"chase{ln}"] = (lambda i, ln=ln: yk.yk_chase(sp(S_D), vp(nxt), ctypes.c_longlong(NCH), HOPS, ln, vp(cbuf), i, ctypes.c_longlong(chase_seed())), None, "A")
for B, U in ((1, 1), (1, 4), (2, 4), (4, 4), (8, 4), (2, 16)):
    VICT[f"s{B}x{U}"] = (lambda i, B=B, U=U: yk.yk_stream_u(sp(S_D), U, ND * B, vp(sbuf), ctypes.c_size_t(SB), vp(sink)), SB, "A")

# ---------------- prefill loads (graphs on S_P)
from sgl_kernel.flash_attn import flash_attn_with_kvcache as fa
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
set_global_server_args_for_scheduler(ServerArgs(model_path=os.environ.get("X2_MODEL", "/work/<user>/models/Qwen3-30B-A3B-Instruct-2507-FP8")))
from sglang.srt.layers.moe.moe_runner import MoeRunnerConfig
from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import fused_moe
from sglang.srt.layers.moe.topk import StandardTopKOutput
E, H, I, TOP = 128, 2048, 768, 8
mcfg = MoeRunnerConfig(inplace=True)   # inplace=False needs a TP group (job 911421: AssertionError); x is re-copied per call
def moe_w():
    w1 = (torch.randn(E, 2 * I, H, device=dev) * 0.05).to(torch.float8_e4m3fn); w2 = (torch.randn(E, H, I, device=dev) * 0.05).to(torch.float8_e4m3fn)
    s1 = torch.rand(E, 2 * I // 128, H // 128, device=dev) * 0.01; s2 = torch.rand(E, H // 128, I // 128, device=dev) * 0.01
    return w1, w2, s1, s2
WP = moe_w()
tkp = torch.stack([torch.randperm(E, device=dev, generator=gen)[:TOP] for _ in range(2048)]).to(torch.int32)
rp = StandardTopKOutput(topk_weights=torch.full((2048, TOP), 1 / TOP, device=dev), topk_ids=tkp, router_logits=torch.zeros(2048, E, device=dev))
xp0 = torch.randn(2048, H, device=dev, dtype=torch.bfloat16); xp = xp0.clone()
def pmoe_call():
    xp.copy_(xp0)
    fused_moe(xp, WP[0], WP[1], rp, moe_runner_config=mcfg, use_fp8_w8a8=True, w1_scale=WP[2], w2_scale=WP[3], block_shape=[128, 128])
C, N, HQ, HK, D = 4096, 2048, 32, 4, 128
kvp = torch.randn(2, C + N + 8, 1, HK, D, device=dev, dtype=torch.bfloat16, generator=gen)
qp = torch.randn(N, HQ, D, device=dev, dtype=torch.bfloat16, generator=gen)
ptp = torch.arange(C + N, device=dev, dtype=torch.int32).view(1, -1); slp = torch.tensor([C + N], device=dev, dtype=torch.int32)
cuq = torch.tensor([0, N], device=dev, dtype=torch.int32); po = torch.empty(N, HQ, D, device=dev, dtype=torch.bfloat16)
GA = torch.randn(2048, 2048, device=dev, dtype=torch.bfloat16, generator=gen); GB = torch.randn(2048, 6144, device=dev, dtype=torch.bfloat16, generator=gen)
GC = torch.empty(2048, 6144, device=dev, dtype=torch.bfloat16)
PSB = 1 << 30; psbuf = torch.empty(PSB, dtype=torch.uint8, device=dev).fill_(5)
PRE = {
    "pmoe": pmoe_call,
    "fa3p": lambda: fa(q=qp, k_cache=kvp[0], v_cache=kvp[1], page_table=ptp, cache_seqlens=slp, cu_seqlens_q=cuq, max_seqlen_q=N,
                       softmax_scale=D ** -0.5, causal=True, sm_margin=NSM - NP, out=po),
    "gemm": lambda: torch.matmul(GA, GB, out=GC),
    "pstr": lambda: yk.yk_stream_u(sp(S_P), PSTR[1], NP * PSTR[0], vp(psbuf), ctypes.c_size_t(PSB), vp(sink)),
}
# pstr sizing (job 2): job 911421's pstr (2 blocks/SM x U4) moved ~4.0 TB/s alone = a saturated bus. Pick the (blocks/SM, U)
# whose alone bandwidth is closest to YT_PSTR_GBS (default 1800), so the aggressor resembles serving's ~66%-busy DRAM.
PSTR = [2, 4]
if os.environ.get("YT_PSTR_GBS"):
    cal = {}
    for bu in ((1, 1), (2, 1), (4, 1), (1, 4)):
        PSTR[0], PSTR[1] = bu
        with torch.cuda.stream(S_P):
            PRE_PSTR = lambda: yk.yk_stream_u(sp(S_P), PSTR[1], NP * PSTR[0], vp(psbuf), ctypes.c_size_t(PSB), vp(sink))
            PRE_PSTR(); torch.cuda.synchronize()
            e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
            e0.record(S_P); PRE_PSTR(); PRE_PSTR(); e1.record(S_P); torch.cuda.synchronize()
        cal[bu] = 2 * PSB / (e0.elapsed_time(e1) * 1e-3) / 1e9
    tgt = float(os.environ["YT_PSTR_GBS"]); best = min(cal, key=lambda k: abs(cal[k] - tgt)); PSTR[0], PSTR[1] = best
    print("pstr calibration (blocks/SM, U) -> GB/s alone: " + ", ".join(f"{k}:{v:.0f}" for k, v in cal.items()) + f"; using {best}", flush=True)
PRE = {k: v for k, v in PRE.items() if k in os.environ.get("YT_LOADS", "pmoe,fa3p,gemm,pstr").split(",")}
GRAPH, GMS, PCALL = {}, {}, {}
for name, fn in PRE.items():
    try:
        with torch.cuda.stream(S_P):
            for _ in range(3): fn()
            torch.cuda.synchronize()
            e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
            e0.record(S_P)
            for _ in range(5): fn()
            e1.record(S_P); torch.cuda.synchronize(); tc = e0.elapsed_time(e1) / 5
            k = max(1, round(8.0 / tc))
            gph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gph, stream=S_P):
                for _ in range(k): fn()
            torch.cuda.synchronize()
            for _ in range(2): gph.replay()
            torch.cuda.synchronize()
            e0.record(S_P)
            for _ in range(3): gph.replay()
            e1.record(S_P); torch.cuda.synchronize()
        GRAPH[name] = gph; GMS[name] = e0.elapsed_time(e1) / 3; PCALL[name] = (k, tc)
        extra = f" (~{603e6 / (tc * 1e-3) / 1e9:.0f} GB/s of expert weights)" if name == "pmoe" else (f" ({PSB / (tc * 1e-3) / 1e9:.0f} GB/s)" if name == "pstr" else "")
        print(f"load {name}: eager call {tc * 1e3:.0f} us{extra}, graph of {k} calls = {GMS[name]:.2f} ms", flush=True)
    except Exception as ex:
        print(f"load {name}: FAILED {ex!r}", flush=True)

# ---------------- part B victims (each optional)
def add_b(name, fn):
    try:
        with torch.cuda.stream(S_D):
            for _ in range(3): fn(0)
        torch.cuda.synchronize(); VICT[name] = (fn, None, "B"); print(f"victim {name}: ok", flush=True)
    except Exception as ex:
        print(f"victim {name}: FAILED {ex!r}", flush=True)
PG, CTX = 256, 2048
npg = CTX // PG; NPAGES = 128 * npg + 8
kc = torch.randn(NPAGES, PG, HK, D, device=dev, dtype=torch.bfloat16, generator=gen); vc = torch.randn_like(kc)
ptab = torch.randperm(NPAGES - 8, device=dev, generator=gen).to(torch.int32).view(128, npg).contiguous()
sl = torch.full((128,), CTX, device=dev, dtype=torch.int32)
qd = torch.randn(128, HQ, D, device=dev, dtype=torch.bfloat16, generator=gen)
try:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from x3_v6py import V6
    for bs in (48, 128):
        k6 = V6(bs, HQ, D, 1, 1402, dev, 1, 0)
        q_ = qd[:bs].contiguous(); pt_ = ptab[:bs].contiguous(); sl_ = sl[:bs].contiguous()
        add_b(f"v6_{bs}", lambda i, k6=k6, q_=q_, pt_=pt_, sl_=sl_: k6(q_, kc, vc, pt_, sl_, D ** -0.5))
        if f"v6_{bs}" in VICT:
            with torch.cuda.stream(S_D):
                o6 = k6(q_, kc, vc, pt_, sl_, D ** -0.5).float()
                of = fa(q=q_.view(bs, 1, HQ, D), k_cache=kc, v_cache=vc, page_table=pt_, cache_seqlens=sl_, max_seqlen_q=1,
                        softmax_scale=D ** -0.5, causal=True).view(bs, HQ, D).float()
            torch.cuda.synchronize(); print(f"v6_{bs} vs FA3 max_rel {float((o6 - of).abs().max() / of.abs().max()):.2e}", flush=True)
except Exception as ex:
    print(f"v6 setup FAILED {ex!r}", flush=True)
add_b("fa3d_128", lambda i: fa(q=qd.view(128, 1, HQ, D), k_cache=kc, v_cache=vc, page_table=ptab, cache_seqlens=sl, max_seqlen_q=1,
                               softmax_scale=D ** -0.5, causal=True, sm_margin=NSM - ND))
try:
    WD = moe_w()
    tkd = torch.load(os.environ.get("VP_X4_TOPK", "/work/<user>/vp/pqf_846929/topk/topk_ids_layer3_idx0.pt")).to(dev)[:128].to(torch.int32)
    print(f"decode routing: dump, {int(torch.unique(tkd).numel())} distinct experts in 128 rows", flush=True)
except Exception as ex:
    tkd = torch.stack([torch.randperm(E, device=dev, generator=gen)[:TOP] for _ in range(128)]).to(torch.int32)
    print(f"decode routing: dump unavailable ({ex!r}), uniform random", flush=True)
for bs in (48, 128):
    rd = StandardTopKOutput(topk_weights=torch.full((bs, TOP), 1 / TOP, device=dev), topk_ids=tkd[:bs].contiguous(), router_logits=torch.zeros(bs, E, device=dev))
    xd0 = torch.randn(bs, H, device=dev, dtype=torch.bfloat16); xd = xd0.clone()
    def moe_dec(i, rd=rd, xd=xd, xd0=xd0):
        xd.copy_(xd0)
        fused_moe(xd, WD[0], WD[1], rd, moe_runner_config=mcfg, use_fp8_w8a8=True, w1_scale=WD[2], w2_scale=WD[3], block_shape=[128, 128])
    add_b(f"moe_{bs}", moe_dec)
try:
    import deep_gemm
    from sglang.srt.layers import deep_gemm_wrapper
    from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_group_quant_fp8, w8a8_block_fp8_matmul_deepgemm
    deep_gemm.set_num_sms(ND); print(f"deep_gemm num_sms -> {deep_gemm.get_num_sms()}", flush=True)
    NW = 16; NQ, KQ = 5120, 2048
    WQ = [(torch.randn(NQ, KQ, device=dev) * 0.05).to(torch.float8_e4m3fn) for _ in range(NW)]
    WS = [torch.rand(NQ // 128, KQ // 128, device=dev, dtype=torch.float32) * 0.01 for _ in range(NW)]
    for M in (48, 128):
        with torch.cuda.stream(S_D):
            xq, xs = sglang_per_token_group_quant_fp8(torch.randn(M, KQ, device=dev, dtype=torch.bfloat16), 128, column_major_scales=True,
                                                      scale_tma_aligned=True, scale_ue8m0=deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0)
        add_b(f"dg_{M}", lambda i, xq=xq, xs=xs: w8a8_block_fp8_matmul_deepgemm(xq, WQ[i % NW], xs, WS[i % NW], [128, 128], torch.bfloat16))
except Exception as ex:
    print(f"deep_gemm setup FAILED {ex!r}", flush=True)

# spin calibration: ~200 us alone
with torch.cuda.stream(S_D):
    for _ in range(3): VICT["spin"][0](0)
    e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
    e0.record(S_D); VICT["spin"][0](0); e1.record(S_D); torch.cuda.synchronize()
    SPIN_IT[0] = max(1000, int(SPIN_IT[0] * 200.0 / (e0.elapsed_time(e1) * 1e3)))
print(f"spin iters {SPIN_IT[0]}", flush=True)
with torch.cuda.stream(S_D):
    for nm, (fn, _, _) in VICT.items():
        if nm.startswith("chase") or nm.startswith("s"): fn(0)
torch.cuda.synchronize()
# job 2: every victim except chase is timed as a CUDA graph of K calls (~1.5 ms) so the host launch gap is not inside the
# e0->e1 bracket (job 911421 timed single eager calls: part B ratios biased towards 1, dg_48 == dg_128 == 58 us).
VK = {}
if os.environ.get("YT_VGRAPH", "1") == "1":
    for nm in list(VICT):
        if nm.startswith("chase"): continue
        fn, nb_, part = VICT[nm]
        try:
            with torch.cuda.stream(S_D):
                for _ in range(2): fn(0)
                torch.cuda.synchronize()
                e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
                e0.record(S_D)
                for i in range(4): fn(i)
                e1.record(S_D); torch.cuda.synchronize(); tc = e0.elapsed_time(e1) / 4
                k = max(1, round(1.5 / tc))
                gv = torch.cuda.CUDAGraph()
                with torch.cuda.graph(gv, stream=S_D):
                    for i in range(k): fn(i)
                torch.cuda.synchronize(); gv.replay(); torch.cuda.synchronize()
            VICT[nm] = (lambda i, gv=gv: gv.replay(), nb_, part); VK[nm] = k
            print(f"victim {nm}: graph of {k} calls (eager call {tc * 1e3:.1f} us)", flush=True)
        except Exception as ex:
            torch.cuda.synchronize(); print(f"victim {nm}: graph FAILED {ex!r} -> stays eager (single call per sample)", flush=True)
print(f"setup done {time.time() - T_START:.0f} s; victims {list(VICT)}; loads {list(GRAPH)}", flush=True)

# ---------------- one arm
DUTY = [float(x) for x in os.environ.get("YT_DUTY", "60,40").split(",")]
def arm(vname, lname, secs, rep, tag=""):
    fn = VICT[vname][0] if vname != "none" else None
    R = max(1, round(DUTY[0] / GMS[lname])) if lname != "none" else 0
    samples, bursts, rev = [], [], []
    last = None; bev = None; off_until = 0.0; nb = 0
    torch.cuda.synchronize(); t0 = time.time(); t_end = t0 + secs
    while True:
        now = time.time()
        if lname != "none":
            if bev is None and now >= off_until and now < t_end and 2 * nb + 2 <= pb_p.numel() // 2:
                with torch.cuda.stream(S_P):
                    probe(S_P, pb_p, 2 * nb); e0 = torch.cuda.Event(enable_timing=True); e0.record(S_P)
                    for _ in range(R): GRAPH[lname].replay()
                    e1 = torch.cuda.Event(enable_timing=True); e1.record(S_P); probe(S_P, pb_p, 2 * nb + 1)
                bursts.append(nb); rev.append((e0, e1)); bev = e1; nb += 1
            elif bev is not None and bev.query():
                bev = None; off_until = time.time() + DUTY[1] / 1000.0
        if fn is not None and now < t_end and len(samples) < MAXS and (last is None or last.query()):
            i = len(samples)
            with torch.cuda.stream(S_D):
                probe(S_D, pb_d, 2 * i); torch.cuda._sleep(40000)   # GPU-side ~20 us cover for the host launch gap
                e0 = torch.cuda.Event(enable_timing=True); e0.record(S_D)
                fn(i)
                e1 = torch.cuda.Event(enable_timing=True); e1.record(S_D); probe(S_D, pb_d, 2 * i + 1)
            samples.append((e0, e1)); last = e1
        elif now >= t_end and bev is None:
            break
        elif fn is None:
            time.sleep(0.0002)
    torch.cuda.synchronize(); t1 = time.time()
    r = dict(victim=vname, load=lname, rep=rep, tag=tag, duty=list(DUTY), secs=round(t1 - t0, 2))
    r.update(smi_window(t0 + 0.05, t1))
    if lname != "none":
        P = pb_p[:4 * nb].view(-1, 2)[:, 0].cpu().tolist()
        B = [(P[2 * b], P[2 * b + 1]) for b in range(nb)]
        bms = [x.elapsed_time(y) for x, y in rev]
        r.update(n_burst=nb, burst_ms=round(statistics.median(bms), 2), pre_call_us=round(statistics.median(bms) / (R * PCALL[lname][0]) * 1e3, 1),
                 R=R)
    else:
        B = []
    if fn is not None:
        n = len(samples)
        Pd = pb_d[:4 * n].view(-1, 2)[:, 0].cpu().tolist()
        us = [x.elapsed_time(y) * 1e3 / VK.get(vname, 1) for x, y in samples]   # per call
        if vname.startswith("chase"):
            cb = cbuf[:2 * n].view(-1, 2).cpu().tolist(); us = [c[0] / 1e3 for c in cb]; cyc = [c[1] for c in cb]
        on, off = [], []
        for i in range(n):
            s0, s1 = Pd[2 * i], Pd[2 * i + 1]
            if any(bs <= s0 and s1 <= be for bs, be in B): on.append(i)
            elif all(s1 < bs or s0 > be for bs, be in B): off.append(i)
        def med(ix, arr=us): return statistics.median(arr[j] for j in ix) if ix else None
        def pct(ix, q):
            v = sorted(us[j] for j in ix)
            return v[min(len(v) - 1, int(q * len(v)))] if v else None
        allix = list(range(n))
        r.update(K=VK.get(vname, 1), n=n, n_on=len(on), n_off=len(off), us_all=med(allix), us_on=med(on), us_off=med(off), us_on_p90=pct(on, 0.9),
                 us_all_p90=pct(allix, 0.9))
        if vname.startswith("chase"):
            r.update(ns_hop_on=med(on) * 1e3 / HOPS if on else None, ns_hop_off=med(off) * 1e3 / HOPS if off else None,
                     ns_hop_all=med(allix) * 1e3 / HOPS, cyc_hop_on=med(on, cyc) / HOPS if on else None, cyc_hop_all=med(allix, cyc) / HOPS)
        nb_ = VICT[vname][1]
        if nb_:
            r.update(GBs_on=nb_ / med(on) / 1e3 if on else None, GBs_off=nb_ / med(off) / 1e3 if off else None, GBs_all=nb_ / med(allix) / 1e3)
    return r

def over_budget(): return time.time() - T_START > BUDGET

# ---------------- pilot (power): spin alone + spin under each load; decide duty once
SECS = float(os.environ.get("YT_SECS", "1.5"))
pil = [arm("spin", "none", 1.0, -1, "pilot")]; emit(pil[0])
for ln in (GRAPH if os.environ.get("YT_PILOT", "1") == "1" else []):
    r = arm("spin", ln, SECS, -1, "pilot"); emit(r); pil.append(r)
base = pil[0]["us_all"]
worst = max((r["us_on"] or 0) / base for r in pil[1:]) if len(pil) > 1 else 0
capped = any(r["cap"] for r in pil)
print(f"pilot: worst spin on/alone {worst:.3f}, power cap seen {capped}", flush=True)
if os.environ.get("YT_PILOT", "1") != "1":
    print(f"pilot skipped (YT_PILOT=0); duty {DUTY}", flush=True)
elif capped or worst > 1.03:
    DUTY[0], DUTY[1] = 40.0, 60.0
    print("pilot -> duty switched to 40/60 (pre-registered rule)", flush=True)
else:
    print("pilot -> duty stays 60/40", flush=True)

# ---------------- main
REPS = int(os.environ.get("YT_REPS", "2"))
PARTS = os.environ.get("YT_PARTS", "A,B").split(",")
LOADS = list(GRAPH)
skipped = 0
for part in PARTS:
    vs = [v for v, (_, _, p) in VICT.items() if p == part]
    for rep in range(REPS):
        print(f"== part {part} rep {rep} {time.strftime('%T')} ({time.time() - T_START:.0f} s)", flush=True)
        cells = [(v, "none") for v in vs] + [(v, l) for v in vs for l in LOADS]
        if part == "A": cells += [("none", l) for l in LOADS]
        random.Random(rep * 101 + len(part)).shuffle(cells)
        for v, l in cells:
            if over_budget(): skipped += 1; continue
            try:
                emit(arm(v, l, float(os.environ.get("YT_SECS_ALONE", "1.0")) if l == "none" else SECS, rep))
            except Exception as ex:
                print(f"arm {v}|{l} FAILED {ex!r}", flush=True)
print(f"ylat done {time.time() - T_START:.0f} s, skipped {skipped} arms (budget {BUDGET:.0f} s)", flush=True)
