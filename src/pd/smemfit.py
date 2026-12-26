"""smemfit.py -- can a different prefill fused_moe footprint leave room for decode blocks on the same SM? (2026-12-27)
New file. Mechanics (rings, stamps, pacing, arm loop, layer shapes) copied from bwattr.py; bwattr.py / bwattr_k.cu are not modified.
No kernel code changes: only the Triton config (BLOCK_M / BLOCK_N / num_stages) of the PREFILL fused_moe is replaced.

Per-block shared memory of fused_moe = num_stages * BLOCK_K * (BLOCK_M + BLOCK_N)   (matches ncu 991230: 72 / 54 / 30 KB)
Pool per SM ~ 227 KB. Prefill configs (up and down, BLOCK_K 128, other fields = tuned entry):
  C72  BM64 BN128 s3  72 KB x3 -> 11 KB left   current serving config (baseline)
  C48  BM64 BN128 s2  48 KB x4 -> 35 KB left   naive shrink: predicted to be refilled by prefill itself
  C96  BM64 BN128 s4  96 KB x2 -> 35 KB left   control: also 2 prefill blocks / SM, but no room for a 54 KB decode block
  C80a BM64 BN256 s2  80 KB x2 -> 67 KB left   fits decode fused_moe (54 / 30 KB)
  C80b BM64 BN64  s5  80 KB x2 -> 67 KB left   same footprint, smaller tile, deeper pipeline
  C80c BM32 BN128 s4  80 KB x2 -> 67 KB left   same footprint, smaller BLOCK_M
Stamps split every layer into G1 (DeepGEMM qkv) / ATT (FA3) / G2 (DeepGEMM o) / MOE, for both phases, so the loss can be read for
  "decode MOE while prefill MOE runs" (the pair this knob can change) separately from the pairs it cannot change.
modes: --mode ncu | ncuparse --csv F | main      env: BA_LIB, SF_MODEL, SF_REPS, SF_SECS, SF_BUDGET_S, VP_X4_TOPK (optional)
"""
import argparse, collections, csv, ctypes, importlib, json, os, random, statistics as st, subprocess, sys, threading, time
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--mode", default="main"); ap.add_argument("--csv")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
T_START = time.time()
OVER = {"C72": {}, "C48": dict(num_stages=2), "C96": dict(num_stages=4), "C80a": dict(BLOCK_SIZE_N=256, num_stages=2),
        "C80b": dict(BLOCK_SIZE_N=64, num_stages=5), "C80c": dict(BLOCK_SIZE_M=32, num_stages=4)}
CFGS = list(OVER); TS = [2048, 8192]; BSS = [32, 128]
UIDS = {1 + i * len(CFGS) + j: f"P{T}:{c}" for i, T in enumerate(TS) for j, c in enumerate(CFGS)}
UIDS.update({51: "PL2048", 52: "PL8192", 61: "D32", 62: "D128"})
SMEM_POOL, REG_POOL, WARP_POOL = 232448, 65536, 64


def ncuparse(path, out):
    rows = list(csv.reader(open(path, errors="replace")))
    hi = next(i for i, r in enumerate(rows) if "Kernel Name" in r)
    h = rows[hi]; c = {k: i for i, k in enumerate(h)}
    def num(r, k):
        try: return float(r[c[k]].replace(",", ""))
        except Exception: return float("nan")
    units, cur = {}, None
    for r in rows[hi + 1:]:
        if len(r) != len(h): continue
        try: int(r[c["ID"]])
        except Exception: continue
        nm = r[c["Kernel Name"]]
        if "k_marker" in nm: cur = UIDS.get(int(num(r, "launch__grid_size"))); continue
        if cur is None or "k_stamp" in nm: continue
        units.setdefault(cur, []).append(dict(
            name=nm[:70], grid=num(r, "launch__grid_size"), thr=num(r, "launch__block_size"),
            smem=num(r, "launch__shared_mem_per_block_dynamic") + num(r, "launch__shared_mem_per_block_static"),
            regs=num(r, "launch__registers_per_thread"), us=num(r, "gpu__time_duration.sum") / 1e3,
            mb=(num(r, "dram__bytes_read.sum") + num(r, "dram__bytes_write.sum")) / 1e6,
            occ=num(r, "sm__warps_active.avg.pct_of_peak_sustained_active")))
    def nmax(k):
        lim = [32]
        if k["smem"] > 0: lim.append(int(SMEM_POOL // k["smem"]))
        ra = -(-int(k["regs"]) // 8) * 8 if k["regs"] == k["regs"] else 0
        if ra: lim.append(int(REG_POOL // (k["thr"] * ra)))
        lim.append(int(WARP_POOL // max(1, -(-int(k["thr"]) // 32))))
        return min(lim), ra
    for u, ks in units.items():
        for k in ks:
            k["nmax"], k["regs_alloc"] = nmax(k)
            print(f"ncu {u:12s} {k['name'][:44]:44s} {k['us']:8.1f} us {k['mb']:7.1f} MB grid {k['grid']:6.0f} thr {k['thr']:4.0f} "
                  f"smem {k['smem'] / 1024:5.1f} KB regs {k['regs']:4.0f} nmax/SM {k['nmax']} occ {k['occ']:.0f}%")
    big = lambda ks: [k for k in ks if k["smem"] >= 16 * 1024]
    fit = {}
    for u in [x for x in units if ":" in x]:
        for pi, p in enumerate(big(units[u])):
            left = (SMEM_POOL - p["nmax"] * p["smem"], REG_POOL - p["nmax"] * p["thr"] * p["regs_alloc"], WARP_POOL - p["nmax"] * p["thr"] / 32)
            for dn in ("D32", "D128"):
                for di, d in enumerate(big(units.get(dn, []))):
                    ok = d["smem"] <= left[0] and d["thr"] * d["regs_alloc"] <= left[1] and d["thr"] / 32 <= left[2]
                    fit[f"{u}#{pi}|{dn}#{di}:{d['name'][:16]}"] = dict(ok=bool(ok), left_smem_kb=left[0] / 1024, left_regs=left[1], need_smem_kb=d["smem"] / 1024,
                                                                   need_regs=d["thr"] * d["regs_alloc"])
    json.dump(dict(units=units, fit=fit), open(os.path.join(out, "ncu_fit.json"), "w"), indent=1)
    good = []
    for u in [x for x in units if ":" in x]:
        moe = [v["ok"] for k, v in fit.items() if k.startswith(u + "#") and "fused_moe" in k]
        print(f"fit {u:12s} decode fused_moe blocks that fit next to a full set of prefill blocks: {sum(moe)}/{len(moe)}")
        if ":C80" in u and moe and all(moe): good.append(u)
    print("GATE", "PASS" if good else "FAIL", good); return 0 if good else 7


if a.mode == "ncuparse": sys.exit(ncuparse(a.csv, a.out))

import numpy as np
import torch
SECS = float(os.environ.get("SF_SECS", "0.8")); REPS = int(os.environ.get("SF_REPS", "3")); BUDGET = float(os.environ.get("SF_BUDGET_S", "540")); LD = 8
dev = torch.device("cuda", 0); torch.cuda.set_device(dev); NSM = torch.cuda.get_device_properties(0).multi_processor_count
LOG = open(os.path.join(a.out, f"sf_{a.mode}.jsonl"), "a")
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
STAMPS = [a.mode == "main"]
def stamp(tag):
    if STAMPS[0]: ck(lib.ba_stamp(sp(torch.cuda.current_stream()), tp(ring), tp(ctr), U64(NR - 1), U64(tag)), "stamp")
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
mcfg = MoeRunnerConfig(inplace=True)
def moe_w():
    return ((torch.randn(E, 2 * I, H, device=dev) * 0.05).to(torch.float8_e4m3fn), (torch.randn(E, H, I, device=dev) * 0.05).to(torch.float8_e4m3fn),
            torch.rand(E, 2 * I // 128, H // 128, device=dev) * 0.01, torch.rand(E, H // 128, I // 128, device=dev) * 0.01)
WP, WD = moe_w(), moe_w()
class Gemm:
    def __init__(self, N, K):
        self.w = (torch.randn(N, K, device=dev) * 0.05).to(torch.float8_e4m3fn); self.ws = torch.rand(N // 128, K // 128, device=dev) * 0.01
    def __call__(self, x):
        xq, xs = sglang_per_token_group_quant_fp8(x, 128, column_major_scales=True, scale_tma_aligned=True, scale_ue8m0=UE8)
        return w8a8_block_fp8_matmul_deepgemm(xq, self.w, xs, self.ws, [128, 128], torch.bfloat16)
GP = (Gemm(5120, 2048), Gemm(2048, 4096)); GD = (Gemm(5120, 2048), Gemm(2048, 4096))
def moe(x, W, r): return FM.fused_moe(x, W[0], W[1], r, moe_runner_config=mcfg, use_fp8_w8a8=True, w1_scale=W[2], w2_scale=W[3], block_shape=[128, 128])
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
def prefill_layer(T):
    p = prefill_data(T)
    def f():
        stamp(110); GP[0](p["x"])
        stamp(111); flash_attn_varlen_func(p["q"], p["k"], p["v"], p["cu"], p["cu"], max_seqlen_q=T, max_seqlen_k=T, softmax_scale=D ** -0.5, causal=True)
        stamp(112); GP[1](p["ob"])
        p["xm"].copy_(p["xm0"]); stamp(113); moe(p["xm"], WP, p["r"])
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
    def f(i=0):
        stamp(4 * i); GD[0](x)
        stamp(4 * i + 1); flash_attn_with_kvcache(q=qd, k_cache=kc, v_cache=vc, page_table=pt, cache_seqlens=sl, max_seqlen_q=1, softmax_scale=D ** -0.5, causal=True)
        stamp(4 * i + 2); GD[1](ob)
        xm.copy_(xm0); stamp(4 * i + 3); moe(xm, WD, r)
    return f

# ---------------- correctness gate: same inputs, every config against C72
def check_configs():
    for T in TS:
        p = prefill_data(T); ref = None
        for c in CFGS:
            CUR[0] = c; x = p["xm0"].clone(); o = moe(x, WP, p["r"]); o = (o if isinstance(o, torch.Tensor) else x).float()
            if ref is None: ref = o.clone(); rel = 0.0
            else: rel = float((o - ref).norm() / ref.norm())
            ok = bool(torch.isfinite(o).all()) and float(ref.norm()) > 0 and rel < 5e-3
            u, d = SEEN[(T, c)]; f = lambda z: f"BM{z['BLOCK_SIZE_M']} BN{z['BLOCK_SIZE_N']} BK{z['BLOCK_SIZE_K']} s{z['num_stages']} w{z['num_warps']}"
            emit(dict(kind="check", T=T, cfg=c, rel=rel, ok=ok, up={k: v for k, v in u.items()}, down={k: v for k, v in (d or {}).items()}))
            print(f"check T{T} {c}: up {f(u)} | down {f(d)} | rel err vs C72 {rel:.2e} {'ok' if ok else 'FAIL'}", flush=True)
            if not ok: stop(f"T{T} {c} output differs from C72 (rel {rel:.2e})")
            if c == "C72" and (u["BLOCK_SIZE_M"], u["BLOCK_SIZE_N"], u["num_stages"]) != (64, 128, 3): stop(f"baseline config is not the tuned one: {u}")
    CUR[0] = "C72"

if a.mode == "ncu":
    pl = {T: prefill_layer(T) for T in TS}; dl = {bs: decode_layer(bs) for bs in BSS}; s = torch.cuda.current_stream()
    def unit(nm):
        if nm.startswith("PL"): CUR[0] = "C72"; pl[int(nm[2:])]()
        elif nm[0] == "D": dl[int(nm[1:])]()
        else: t, c = nm[1:].split(":"); CUR[0] = c; p = prefill_data(int(t)); p["xm"].copy_(p["xm0"]); moe(p["xm"], WP, p["r"])
    check_configs()
    for nm in UIDS.values(): unit(nm)
    torch.cuda.synchronize(); torch.cuda.nvtx.range_push("bw")
    for uid, nm in UIDS.items(): ck(lib.ba_marker(sp(s), uid, tp(sink)), "marker"); unit(nm); torch.cuda.synchronize()
    ck(lib.ba_marker(sp(s), 99, tp(sink)), "marker"); torch.cuda.synchronize(); torch.cuda.nvtx.range_pop(); print("smemfit ncu done", flush=True); sys.exit(0)

# ---------------- main: capture
check_configs()
def capture(fn, s, warm=3):
    with torch.cuda.stream(s):
        for _ in range(warm): fn()
    torch.cuda.synchronize(); g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(s):
        with torch.cuda.graph(g, stream=s): fn()
    torch.cuda.synchronize(); return g
DEC = {}
for bs in BSS:
    fl = decode_layer(bs)
    def dgraph(fl=fl):
        for i in range(LD): fl(i)
        stamp(4 * LD)
    DEC[bs] = capture(dgraph, S_DEC)
UNITS = {}
for T in TS:
    for c in CFGS: CUR[0] = c; UNITS[f"P{T}:{c}"] = capture(prefill_layer(T), S_PRE); print(f"{el()} captured P{T}:{c}, mem {torch.cuda.memory_reserved() >> 30} GB", flush=True)
CUR[0] = "C72"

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
SEG = ("G1", "ATT", "G2", "MOE")
def analyze(n):
    n = min(n, NR); r = ring[: 2 * n].view(n, 2).cpu().numpy(); o = np.argsort(r[:, 0], kind="stable"); t = r[o, 0].astype(np.float64); tag = r[o, 1]
    if n < 20: return dict(err_an="few stamps")
    W0 = t[0] + 0.15 * (t[-1] - t[0]); W1 = t[-1] - 0.05 * (t[-1] - t[0]); win = W1 - W0; res = dict(win_ms=win / 1e6)
    pm = tag >= 100; pt, pg = t[pm], tag[pm]; iv = {}
    if len(pg):
        nxt = {110: 111, 111: 112, 112: 113, 113: 101, 100: 110, 101: 102}
        for g0, g1 in nxt.items():
            i = np.nonzero((pg[:-1] == g0) & (pg[1:] == g1))[0]; iv[g0] = (pt[i], pt[i + 1])
        i = np.nonzero(pg == 100)[0]; j = np.nonzero(pg == 101)[0]; k = min(len(i), len(j))
        if k > 2:
            bs_ = pt[i]; be_ = pt[j]; be_ = be_[np.searchsorted(be_, bs_[0]):]; k = min(len(bs_), len(be_)); bs_, be_ = bs_[:k], be_[:k]; iv["work"] = (bs_, be_)
            inw = (bs_ >= W0) & (bs_ < W1); res.update(pre_layers=int(inw.sum()), pre_rate=float(inw.sum() / (win / 1e9)))
            res["pre_busy"] = float(np.clip(np.minimum(be_, W1) - np.maximum(bs_, W0), 0, None).sum() / win)
            res["pre_seg_us"] = {SEG[g - 110]: float(np.mean((iv[g][1] - iv[g][0])[(iv[g][0] >= W0) & (iv[g][1] <= W1)]) / 1e3) for g in (110, 111, 112, 113) if len(iv[g][0])}
    def cover(x0, x1, key):
        if key not in iv or not len(iv[key][0]): return np.zeros_like(x0)
        b, e = iv[key]; cum = np.concatenate([[0.0], np.cumsum(e - b)])
        def B(x):
            k = np.searchsorted(b, x, side="right") - 1; kk = np.clip(k, 0, len(b) - 1)
            return np.where(k >= 0, cum[kk] + np.clip(np.minimum(x, e[kk]) - b[kk], 0, None), 0.0)
        return (B(x1) - B(x0)) / np.maximum(1.0, x1 - x0)
    dm = tag < 100; dt, dg = t[dm], tag[dm]; ok = (dg[:-1] + 1 == dg[1:]) & (dg[:-1] < 4 * LD); a0, a1, sg = dt[:-1][ok], dt[1:][ok], dg[:-1][ok] % 4
    if len(a0):
        s4 = np.nonzero(dg[:-4] % 4 == 0)[0]; s4 = s4[dg[s4] + 4 == dg[s4 + 4]] if len(s4) else s4
        l0, l1 = dt[s4], dt[s4 + 4]; w = (l0 >= W0) & (l1 <= W1); dur = (l1 - l0)[w]
        res.update(dec_n=int(w.sum()), dec_rate=float(w.sum() / (win / 1e9)), dec_mean_us=float(dur.mean() / 1e3), dec_p99_us=float(np.percentile(dur, 99) / 1e3))
        m = {}
        for i, nm in enumerate(SEG):
            q = (sg == i) & (a0 >= W0) & (a1 <= W1); x0, x1 = a0[q], a1[q]; d = (x1 - x0) / 1e3; m[nm] = dict(all=[int(q.sum()), float(d.mean()) if len(d) else None])
            for g in (110, 111, 112, 113):
                on = cover(x0, x1, g) >= 0.9; m[nm]["on_" + SEG[g - 110]] = [int(on.sum()), float(d[on].mean()) if on.any() else None]
        res["dec_seg_us"] = m
    return res
def run_arm(label, bs, unit, duty=1.0, rep=0):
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
    h0 = time.time(); j0 = energy(); [x.start() for x in ths]; time.sleep(SECS); ev.set(); [x.join() for x in ths]; torch.cuda.synchronize(); j1 = energy(); h1 = time.time()
    n = int(ctr.item()); d = dict(kind="arm", label=label, rep=rep, bs=bs, unit=unit, duty=duty, t0=h0, stamps=n, err=err, joule=(j1 - j0) if j0 is not None else None,
                                  secs=h1 - h0, **analyze(n), **smi_window(h0 + 0.15 * SECS, h1))
    emit(d); return d
def arm_list(rep):
    arms = [(f"P{T}:{c}|bs{bs}", bs, f"P{T}:{c}", 1.0) for T in TS for bs in BSS for c in CFGS]
    arms += [(f"P{T}:C72@d{dd:.2f}|bs{bs}", bs, f"P{T}:C72", dd) for T in TS for bs in BSS for dd in (0.85, 0.70, 0.55)]
    arms += [(f"P{T}:{c}|alone", None, f"P{T}:{c}", 1.0) for T in TS for c in CFGS]
    random.Random(7000 + rep).shuffle(arms); refs = [(f"D|bs{bs}", bs, None, 1.0) for bs in BSS]; out = []
    for i, x in enumerate(arms):
        if i % 8 == 0: out += refs
        out.append(x)
    return out + refs
run_arm("warm", 128, "P2048:C72"); done = 0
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
emit(dict(kind="done", complete_reps=done)); print(f"{el()} smemfit main done, complete reps {done}", flush=True)
