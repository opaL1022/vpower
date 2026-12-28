"""g2split.py -- which op inside the decode "G2" segment is slowed by prefill, and does the smemfit verdict survive without the harness copy? (2026-12-29)
New file; mechanics copied from smemfit.py (itself from bwattr.py), which stay unchanged. Rules: docs/g2-split-prereg.md.
Job 1135025: the decode segment "G2" (FP8 quant + DeepGEMM o_proj + xm.copy_(xm0)) took 44-79 % of the extra decode time, but G1 (quant + DeepGEMM, no copy)
did not. xm.copy_ only exists in the microbench (it restores the MoE input); serving has no such op. Same-GPU cudaMemcpyAsync needs SMs
(pd/MEASURE.md, "copy engine"), so it may be the op that waits.
decode variants : Cc copy, 4 coarse stamps (as 1135025) | Cf copy, one stamp per op | K copy done by an ordinary kernel (torch.mul) | N no copy (out-of-place MoE)
prefill variants: c copy (as 1135025) | n no copy.  Prefill MoE is stamped per kernel in both.
modes: --mode main | nsys (short, node-level trace for a post-hoc look at the memcpy node)     env: BA_LIB, SF_MODEL, SF_REPS, SF_SECS, SF_BUDGET_S
"""
import argparse, collections, contextlib, ctypes, importlib, json, os, random, statistics as st, subprocess, sys, threading, time
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--mode", default="main"); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
T_START = time.time()
OVER = {"C72": {}, "C96": dict(num_stages=4), "C80b": dict(BLOCK_SIZE_N=64, num_stages=5), "C80c": dict(BLOCK_SIZE_M=32, num_stages=4)}
CFGS = list(OVER); TS = [2048, 8192]; BSS = [32, 128]; DV = ["Cc", "Cf", "K", "N"]
import numpy as np
import torch
SECS = float(os.environ.get("SF_SECS", "0.8")); REPS = int(os.environ.get("SF_REPS", "3")); BUDGET = float(os.environ.get("SF_BUDGET_S", "540")); LD = 8
dev = torch.device("cuda", 0); torch.cuda.set_device(dev); NSM = torch.cuda.get_device_properties(0).multi_processor_count
LOG = open(os.path.join(a.out, f"g2_{a.mode}.jsonl"), "a")
def emit(d): LOG.write(json.dumps(d) + "\n"); LOG.flush()
def stop(msg, code=8): print(f"STOP: {msg}", flush=True); emit(dict(kind="stop", msg=msg)); sys.exit(code)
def el(): return f"{time.time() - T_START:.0f}s"
lib = ctypes.CDLL(os.environ["BA_LIB"]); V = ctypes.c_void_p; U64 = ctypes.c_ulonglong
for f in ("ba_stamp", "ba_mark", "ba_pace", "ba_marker", "ba_hostmapped"): getattr(lib, f).restype = ctypes.c_int
def sp(s): return V(s.cuda_stream)
def tp(t): return V(t.data_ptr())
def ck(rc, what):
    if rc != 0: stop(f"{what} rc {rc}", 9)
S_DEC = torch.cuda.Stream(priority=-1); S_PRE = torch.cuda.Stream(priority=0)
NR = 1 << 21
ring = torch.zeros(2 * NR, dtype=torch.int64, device=dev); ctr = torch.zeros(1, dtype=torch.int64, device=dev)
marks = torch.zeros(4, dtype=torch.int64, device=dev); sink = torch.zeros(4, dtype=torch.int32, device=dev)
cfg_h, cfg_d = V(), V(); ck(lib.ba_hostmapped(8, ctypes.byref(cfg_h), ctypes.byref(cfg_d)), "hostmapped")
CFG = (ctypes.c_ulonglong * 8).from_address(cfg_h.value)
def set_duty(d): CFG[0] = 0; CFG[1] = 0 if d >= 1 else int(round((1 / d - 1) * 65536))
def stamp(tag):
    ck(lib.ba_stamp(sp(torch.cuda.current_stream()), tp(ring), tp(ctr), U64(NR - 1), U64(tag)), "stamp")
def mark(s): ck(lib.ba_mark(sp(s), tp(marks), 0, tp(ring), tp(ctr), U64(NR - 1)), "mark")
def pace(s): ck(lib.ba_pace(sp(s), cfg_d, tp(marks), 0, tp(ring), tp(ctr), U64(NR - 1)), "pace")

# ---------------- model pieces (random FP8 weights, Qwen3-30B-A3B shapes)
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
set_global_server_args_for_scheduler(ServerArgs(model_path=os.environ["SF_MODEL"]))
from sglang.srt.layers.moe.moe_runner import MoeRunnerConfig
from sglang.srt.layers.moe.topk import StandardTopKOutput
FM = importlib.import_module("sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe")
from sgl_kernel.flash_attn import flash_attn_with_kvcache, flash_attn_varlen_func
import deep_gemm
from sglang.srt.layers import deep_gemm_wrapper
from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_group_quant_fp8, w8a8_block_fp8_matmul_deepgemm
UE8 = deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0
CUR = ["C72"]; SEEN = {}; _orig = FM.try_get_optimal_moe_config
def _patched(w1, w2, topk, dtype, M, *ar, **kw):
    r = _orig(w1, w2, topk, dtype, M, *ar, **kw)
    c, (d, mb) = r
    if M in TS:      # prefill only; decode (M = 32 / 128) keeps the tuned entry
        c = {**c, **OVER[CUR[0]]}; d = {**d, **OVER[CUR[0]]}
    SEEN[(M, CUR[0] if M in TS else "tuned")] = (dict(c), dict(d) if d else None)
    return c, (d, mb)
FM.try_get_optimal_moe_config = _patched
E, H, I, TOP, HQ, HK, D = 128, 2048, 768, 8, 32, 4, 128
gen = torch.Generator(device=dev); gen.manual_seed(5); torch.manual_seed(5)
mcfg = {True: MoeRunnerConfig(inplace=True), False: MoeRunnerConfig(inplace=False)}
# out-of-place output: plain torch allocation (no distributed group in this process)
FM.use_symmetric_memory = lambda *x, **k: contextlib.nullcontext(); FM.get_tp_group = lambda *x, **k: None; FM.is_allocation_symmetric = lambda *x, **k: False
# per-kernel stamps inside the PREFILL fused_moe only: 121 up (quant + kernel), 122 act, 123 down (quant + kernel), 124 reduce
PST = [0]; _inv, _act, _red = FM.invoke_fused_moe_kernel, FM.silu_and_mul, FM.moe_sum_reduce
def _pinv(*x, **k):
    if PST[0]: stamp(121 if PST[0] == 1 else 123); PST[0] += 1
    return _inv(*x, **k)
def _pact(*x, **k):
    if PST[0]: stamp(122)
    return _act(*x, **k)
def _pred(*x, **k):
    if PST[0]: stamp(124)
    return _red(*x, **k)
FM.invoke_fused_moe_kernel, FM.silu_and_mul, FM.moe_sum_reduce = _pinv, _pact, _pred
def moe_w():
    return ((torch.randn(E, 2 * I, H, device=dev) * 0.05).to(torch.float8_e4m3fn), (torch.randn(E, H, I, device=dev) * 0.05).to(torch.float8_e4m3fn),
            torch.rand(E, 2 * I // 128, H // 128, device=dev) * 0.01, torch.rand(E, H // 128, I // 128, device=dev) * 0.01)
WP, WD = moe_w(), moe_w()
class Gemm:
    def __init__(self, N, K):
        self.w = (torch.randn(N, K, device=dev) * 0.05).to(torch.float8_e4m3fn); self.ws = torch.rand(N // 128, K // 128, device=dev) * 0.01
    def q(self, x): return sglang_per_token_group_quant_fp8(x, 128, column_major_scales=True, scale_tma_aligned=True, scale_ue8m0=UE8)
    def m(self, z): return w8a8_block_fp8_matmul_deepgemm(z[0], self.w, z[1], self.ws, [128, 128], torch.bfloat16)
GP = (Gemm(5120, 2048), Gemm(2048, 4096)); GD = (Gemm(5120, 2048), Gemm(2048, 4096))
def moe(x, W, r, inplace): return FM.fused_moe(x, W[0], W[1], r, moe_runner_config=mcfg[inplace], use_fp8_w8a8=True, w1_scale=W[2], w2_scale=W[3], block_shape=[128, 128])
def routing(tk): return StandardTopKOutput(topk_weights=torch.full(tk.shape, 1 / TOP, device=dev), topk_ids=tk, router_logits=torch.zeros(tk.shape[0], E, device=dev))
PD = {}
def prefill_data(T):
    if T not in PD:
        tk = torch.rand(T, E, device=dev, generator=gen).topk(TOP, dim=1).indices.to(torch.int32)
        q = torch.randn(T, HQ, D, device=dev, dtype=torch.bfloat16); k = torch.randn(T, HK, D, device=dev, dtype=torch.bfloat16)
        xm0 = torch.randn(T, H, device=dev, dtype=torch.bfloat16)
        PD[T] = dict(r=routing(tk), x=torch.randn(T, H, device=dev, dtype=torch.bfloat16), ob=torch.randn(T, 4096, device=dev, dtype=torch.bfloat16),
                     q=q, k=k, v=torch.randn_like(k), cu=torch.tensor([0, T], device=dev, dtype=torch.int32), xm0=xm0, xm=xm0.clone())
    return PD[T]
def prefill_layer(T, v):
    p = prefill_data(T)
    def f():
        stamp(110); GP[0].m(GP[0].q(p["x"]))
        stamp(111); flash_attn_varlen_func(p["q"], p["k"], p["v"], p["cu"], p["cu"], max_seqlen_q=T, max_seqlen_k=T, softmax_scale=D ** -0.5, causal=True)
        stamp(112); GP[1].m(GP[1].q(p["ob"]))
        if v == "c": stamp(114); p["xm"].copy_(p["xm0"])
        stamp(120); PST[0] = 1; moe(p["xm"] if v == "c" else p["xm0"], WP, p["r"], v == "c"); PST[0] = 0
    return f
CTX = 2048; KEEP = []
def decode_topk(bs):
    f = os.environ.get("VP_X4_TOPK", "")
    if f and os.path.exists(f): return torch.load(f).to(dev).to(torch.int32)[:bs].contiguous(), "dump"
    pop = torch.randn(1, E, device=dev, generator=gen); g = -torch.log(-torch.log(torch.rand(bs, E, device=dev, generator=gen).clamp(1e-6, 1 - 1e-6)))
    return (pop + g).topk(TOP, dim=1).indices.to(torch.int32), "synthetic lognormal(1.0)"
def decode_layer(bs):
    tk, src = decode_topk(bs); r = routing(tk); cnt = torch.bincount(tk.flatten().long(), minlength=E)
    print(f"decode bs {bs}: routing {src}, {int((cnt > 0).sum())} experts, {int(((cnt + 15) // 16).sum())} tiles of 16", flush=True)
    kc = torch.randn(bs * CTX + 8, 1, HK, D, device=dev, dtype=torch.bfloat16); vc = torch.randn_like(kc)
    pt = torch.randperm(bs * CTX, device=dev).to(torch.int32).view(bs, CTX)
    qd = torch.randn(bs, 1, HQ, D, device=dev, dtype=torch.bfloat16); sl = torch.full((bs,), CTX, device=dev, dtype=torch.int32)
    x = torch.randn(bs, H, device=dev, dtype=torch.bfloat16); ob = torch.randn(bs, 4096, device=dev, dtype=torch.bfloat16)
    xm0 = torch.randn(bs, H, device=dev, dtype=torch.bfloat16); xm = xm0.clone(); KEEP.append((r, kc, vc, pt, qd, sl, x, ob, xm0, xm))
    def f(i, v):
        b = 8 * i; fine = v != "Cc"
        stamp(b); z = GD[0].q(x)
        if fine: stamp(b + 1)
        GD[0].m(z)
        stamp(b + 2); flash_attn_with_kvcache(q=qd, k_cache=kc, v_cache=vc, page_table=pt, cache_seqlens=sl, max_seqlen_q=1, softmax_scale=D ** -0.5, causal=True)
        stamp(b + 3); z = GD[1].q(ob)
        if fine: stamp(b + 4)
        GD[1].m(z)
        if v == "N": stamp(b + 6); return moe(xm0, WD, r, False)
        if fine: stamp(b + 5)
        if v == "K": torch.mul(xm0, 1.0, out=xm)
        else: xm.copy_(xm0)
        stamp(b + 6); return moe(xm, WD, r, True)
    f.moe_pair = lambda: (moe(xm0.clone(), WD, r, True).float(), moe(xm0, WD, r, False).float())
    return f

# ---------------- correctness gate: every config, and in-place vs out-of-place, against C72 in place
def rel(o, ref): return float((o - ref).norm() / ref.norm()) if bool(torch.isfinite(o).all()) and float(ref.norm()) > 0 else float("inf")
for T in TS: prefill_data(T)      # same draw order as smemfit.py, so the decode routing is the one of job 1135025
DL = {bs: decode_layer(bs) for bs in BSS}
for T in TS:
    p = prefill_data(T); CUR[0] = "C72"; ref = moe(p["xm0"].clone(), WP, p["r"], True).float()
    for c in CFGS:
        CUR[0] = c; e = rel(moe(p["xm0"], WP, p["r"], False).float(), ref); u = SEEN[(T, c)][0]; emit(dict(kind="check", T=T, cfg=c, rel=e, up=u))
        print(f"check T{T} {c} out-of-place: BM{u['BLOCK_SIZE_M']} BN{u['BLOCK_SIZE_N']} s{u['num_stages']} rel err {e:.2e}", flush=True)
        if not e < 5e-3: stop(f"T{T} {c} output differs (rel {e:.2e})")
for bs in BSS:
    x0, x1 = DL[bs].moe_pair(); e = rel(x1, x0); print(f"check decode bs{bs} out-of-place rel err {e:.2e}", flush=True)
    if not e < 5e-3: stop(f"decode bs{bs} out-of-place output differs")
CUR[0] = "C72"

# ---------------- capture
def capture(fn, s, warm=3):
    with torch.cuda.stream(s):
        for _ in range(warm): fn()
    torch.cuda.synchronize(); g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(s):
        with torch.cuda.graph(g, stream=s): fn()
    torch.cuda.synchronize(); return g
NS = a.mode == "nsys"; DEC, UNITS = {}, {}
for bs in ([128] if NS else BSS):
    for v in (["Cc", "N"] if NS else DV):
        def dgraph(bs=bs, v=v):
            for i in range(LD): DL[bs](i, v)
            stamp(8 * LD)
        DEC[f"{v}{bs}"] = capture(dgraph, S_DEC)
for T in TS:
    for c, v in [("C72", "c"), ("C72", "n")] + ([] if NS else [(c, "n") for c in CFGS[1:]]):
        CUR[0] = c; UNITS[f"P{T}:{c}:{v}"] = capture(prefill_layer(T, v), S_PRE)
CUR[0] = "C72"; print(f"{el()} captured {len(DEC)} decode and {len(UNITS)} prefill graphs, mem {torch.cuda.memory_reserved() >> 30} GB", flush=True)

# ---------------- samplers
SMI = []; GI = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
def sampler():
    p = subprocess.Popen(["nvidia-smi", "-i", GI, "--query-gpu=power.draw.instant,clocks.sm,clocks_event_reasons.active", "--format=csv,noheader,nounits", "-lms", "50"],
                         stdout=subprocess.PIPE, text=True)
    for line in p.stdout: SMI.append((time.time(), line.strip()))
threading.Thread(target=sampler, daemon=True).start()
NV = None
try:
    import pynvml; pynvml.nvmlInit(); NV = pynvml.nvmlDeviceGetHandleByIndex(int(GI)) if GI.isdigit() else pynvml.nvmlDeviceGetHandleByUUID(GI)
    print("power limit W", pynvml.nvmlDeviceGetEnforcedPowerLimit(NV) / 1e3, "uuid", pynvml.nvmlDeviceGetUUID(NV), flush=True)
except Exception as ex: print(f"pynvml unavailable {ex!r}: energy NOT MEASURED", flush=True)
def energy(): return pynvml.nvmlDeviceGetTotalEnergyConsumption(NV) / 1e3 if NV is not None else None
def smi_window(t0, t1):
    pw, ckl, cap = [], [], []
    for (t, r) in list(SMI):
        if t0 <= t <= t1 and r:
            try: x = [v.strip() for v in r.split(",")]; pw.append(float(x[0])); ckl.append(float(x[1])); cap.append(int(x[2], 16))
            except Exception: pass
    return dict(pw=st.mean(pw) if pw else None, clk=st.mean(ckl) if ckl else None, cap_frac=(sum(1 for c in cap if c & 0x4) / len(cap)) if cap else None,
                brake=any(c & 0x88 for c in cap), n_smi=len(pw))

# ---------------- one arm
SEGS = {(0, 1): "q1", (1, 2): "dg1", (0, 2): "G1", (2, 3): "att", (3, 4): "q2", (4, 5): "dg2", (4, 6): "dg2", (5, 6): "cp", (3, 6): "G2", (6, 0): "moe"}
PH = {110: "G1", 111: "ATT", 112: "G2", 114: "CP", 120: "sort", 121: "up", 122: "act", 123: "down", 124: "red"}
def analyze(n):
    n = min(n, NR); r = ring[: 2 * n].view(n, 2).cpu().numpy(); o = np.argsort(r[:, 0], kind="stable"); t = r[o, 0].astype(np.float64); tag = r[o, 1]
    if n < 20: return dict(err_an="few stamps")
    W0 = t[0] + 0.15 * (t[-1] - t[0]); W1 = t[-1] - 0.05 * (t[-1] - t[0]); win = W1 - W0; res = dict(win_ms=win / 1e6)
    pm = tag >= 100; pt, pg = t[pm], tag[pm]; dt, dg = t[~pm], tag[~pm]
    if len(pg) > 3:
        res["pre_layers"] = int(((pg == 100) & (pt >= W0) & (pt < W1)).sum()); res["pre_rate"] = res["pre_layers"] / (win / 1e9)
        d = pt[1:] - pt[:-1]; k = (pt[:-1] >= W0) & (pt[1:] <= W1)
        res["pre_seg_us"] = {nm: float(d[k & (pg[:-1] == g)].mean() / 1e3) for g, nm in PH.items() if (k & (pg[:-1] == g)).any()}
    if len(dg) > 20:
        i0 = np.nonzero(dg % 8 == 0)[0]; j = dg[i0[1:]] == dg[i0[:-1]] + 8; l0, l1 = dt[i0[:-1]][j], dt[i0[1:]][j]; w = (l0 >= W0) & (l1 <= W1); dur = (l1 - l0)[w] / 1e3
        res.update(dec_n=int(w.sum()), dec_rate=float(w.sum() / (win / 1e9)), dec_mean_us=float(dur.mean()), dec_p99_us=float(np.percentile(dur, 99)))
        x0, x1, g0, g1 = dt[:-1], dt[1:], dg[:-1], dg[1:]; ok = (g1 > g0) & (x0 >= W0) & (x1 <= W1); sg = {}
        if len(pg) > 3: at = np.clip(np.searchsorted(pt, x0, side="right") - 1, 0, len(pt) - 2); ph, pe = pg[at], pt[at + 1]
        for (u, v), nm in SEGS.items():
            q = ok & (g0 % 8 == u) & (g1 % 8 == v)
            if not q.any(): continue
            y = (x1 - x0)[q] / 1e3; e = dict(n=int(q.sum()), mean=float(y.mean()), p50=float(np.median(y)), p90=float(np.percentile(y, 90)))
            if len(pg) > 3:     # by the prefill kernel running when the segment starts; rel_end = share that ends within [-5, +20] us of that kernel's end
                e["at"] = {}
                for g, pn in PH.items():
                    z = ph[q] == g
                    if z.any(): lag = (x1[q][z] - pe[q][z]) / 1e3; e["at"][pn] = [int(z.sum()), float(y[z].mean()), float(((lag >= -5) & (lag <= 20)).mean())]
            sg[nm] = e
        res["seg"] = sg
    return res
def run_arm(label, bs, unit, duty=1.0, rep=0, secs=SECS):
    torch.cuda.synchronize(); ctr.zero_(); torch.cuda.synchronize(); set_duty(duty); ev = threading.Event(); err = []
    def dec_loop():
        try:
            q = collections.deque(); g = DEC[bs]
            with torch.cuda.stream(S_DEC):
                while not ev.is_set():
                    g.replay(); e = torch.cuda.Event(); e.record(S_DEC); q.append(e)
                    if len(q) > 2: q.popleft().synchronize()
        except Exception as ex: err.append(repr(ex))
    def pre_loop():
        try:
            g = UNITS[unit]; q = collections.deque()
            with torch.cuda.stream(S_PRE):
                mark(S_PRE)
                while not ev.is_set():
                    g.replay(); pace(S_PRE); mark(S_PRE); e = torch.cuda.Event(); e.record(S_PRE); q.append(e)
                    if len(q) > 4: q.popleft().synchronize()
        except Exception as ex: err.append(repr(ex))
    ths = ([threading.Thread(target=dec_loop)] if bs else []) + ([threading.Thread(target=pre_loop)] if unit else [])
    h0 = time.time(); j0 = energy(); [x.start() for x in ths]; time.sleep(secs); ev.set(); [x.join() for x in ths]; torch.cuda.synchronize(); j1 = energy(); h1 = time.time()
    n = int(ctr.item()); d = dict(kind="arm", label=label, rep=rep, bs=bs, unit=unit, duty=duty, t0=h0, stamps=n, err=err, joule=(j1 - j0) if j0 is not None else None,
                                  secs=h1 - h0, **analyze(n), **smi_window(h0 + 0.15 * secs, h1))
    emit(d); return d
def arm_list(rep):
    arms = [(f"P{T}:C72:{pv}|{dv}{bs}", f"{dv}{bs}", f"P{T}:C72:{pv}", 1.0) for T in TS for bs in BSS
            for dv, pv in (("Cc", "c"), ("Cf", "c"), ("Cf", "n"), ("K", "c"), ("K", "n"), ("N", "c"), ("N", "n"))]
    arms += [(f"P{T}:{c}:n|N{bs}", f"N{bs}", f"P{T}:{c}:n", 1.0) for T in TS for bs in BSS for c in CFGS[1:]]
    arms += [(f"P{T}:C72:n@d{dd:.2f}|N{bs}", f"N{bs}", f"P{T}:C72:n", dd) for T in TS for bs in BSS for dd in (0.85, 0.70, 0.55)]
    arms += [(f"{u}|alone", None, u, 1.0) for u in UNITS]
    random.Random(9000 + rep).shuffle(arms); refs = [(f"D|{k}", k, None, 1.0) for k in DEC]; h = len(arms) // 2
    return refs + arms[:h] + refs + arms[h:] + refs
if NS:
    run_arm("warm", "N128", "P2048:C72:n", secs=0.1); torch.cuda.nvtx.range_push("traced")
    for T in TS:
        for dv, pv in (("Cc", "c"), ("N", "n")):
            torch.cuda.nvtx.range_push(f"arm/P{T}:{pv}|{dv}128"); d = run_arm(f"P{T}:C72:{pv}|{dv}128", f"{dv}128", f"P{T}:C72:{pv}", secs=0.12); torch.cuda.nvtx.range_pop(); print(d["label"], d.get("dec_n"), d["err"], flush=True)
    torch.cuda.nvtx.range_pop(); print("g2split nsys done", flush=True); sys.exit(0)
run_arm("warm", "N128", "P2048:C72:n"); done = 0
for rep in range(REPS):
    L = arm_list(rep); print(f"{el()} rep {rep}: {len(L)} arms", flush=True)
    for x in L:
        if time.time() - T_START > BUDGET: print(f"{el()} budget reached in rep {rep}: this rep is INCOMPLETE", flush=True); break
        d = run_arm(*x, rep=rep)
        if d["err"]: stop(f"arm {x[0]} error {d['err']}")
        if x[1] and not d.get("dec_n"): stop(f"arm {x[0]}: no decode layers")
        if x[2] and not d.get("pre_layers"): stop(f"arm {x[0]}: no prefill layers")
        if d["brake"]: stop(f"arm {x[0]}: hardware slowdown / power brake flag")
    else: done += 1; continue
    break
emit(dict(kind="done", complete_reps=done)); print(f"{el()} g2split main done, complete reps {done}", flush=True)
