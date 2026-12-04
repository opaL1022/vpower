"""yld_cv.py -- smem-carveout check (2026-12-05; pre-registration pd/MEASURE.md "carveout 驗證"). Copy of yld_dec.py (971385; not
modified) with a different pressurer set: none, and {occ_str, meml (yk_rl 264 blocks), inf (yk_rl 736)} x {base (old kernel),
max (PreferredSharedMemoryCarveout = 100), dsm (8 KB dummy dynamic smem)}. Kernels of the variants in yld_cv_k.cu (YC_LIB).
Stage 1 = in-job smoke (1 pass, 0.15 s / 10 probe events, automatic stop checks); stage 2 = formal (DEC_REPS reps, 0.4 s / 40 events).
"""
import argparse, ctypes, json, os, random, statistics, subprocess, sys, threading, time
import torch
from torch.cuda.streams import ExternalStream
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
T_START = time.time()
SMOKE = os.environ.get("BW_SMOKE", "0") == "1"
BUDGET = float(os.environ.get("BW_BUDGET_S", "150" if SMOKE else "420"))
SECS = float(os.environ.get("BW_SECS", "0.2" if SMOKE else "1.0"))
SECS_ALONE = float(os.environ.get("BW_SECS_ALONE", "0.15" if SMOKE else "0.6"))
REPS = int(os.environ.get("BW_REPS", "1" if SMOKE else "3"))
CAPS = [float(x) for x in os.environ.get("BW_CAPS", "4000,3500,3000,2500,2000,1500").split(",")]
DCAPS = [float(x) for x in os.environ.get("BW_DCAPS", "1800,1100,800,500").split(",")]
ROUNDS = int(os.environ.get("BW_ROUNDS", "5" if SMOKE else "40"))
NEV = int(os.environ.get("BW_NEV", "40" if SMOKE else "120"))
ANCHOR = float(os.environ.get("YR_ANCHOR_GBS", "4044"))
DUTY = [40.0, 60.0]
W_BYTES = 128 * (2 * 768 * 2048 + 2048 * 768)
NBD, NBP = 320, 736
dev = torch.device("cuda"); NSM = torch.cuda.get_device_properties(0).multi_processor_count
yk = ctypes.CDLL(os.environ["YK_LIB"]); yk.yk_rl_q_ns.restype = ctypes.c_float
MAXE, SAMP = yk.yk_maxe(), yk.yk_samp(); NS = (NBP * 8 + SAMP - 1) // SAMP
gclib = ctypes.CDLL(os.environ.get("VP_GC_LIB", "vp_gc.so"))
def sp(s): return ctypes.c_void_p(s.cuda_stream)
def vp(t): return ctypes.c_void_p(t.data_ptr())
LOG = open(os.path.join(a.out, "ybw.jsonl"), "a")
def emit(d):
    print("arm " + json.dumps(d), flush=True); LOG.write(json.dumps(d) + "\n"); LOG.flush()
def el(): return f"{time.time() - T_START:.0f} s"
print(f"yld_bwa: NSM {NSM}, smoke {SMOKE}, secs {SECS}/{SECS_ALONE}, reps {REPS}, caps {CAPS}, dcaps {DCAPS}, rounds {ROUNDS}, "
      f"nev {NEV}, budget {BUDGET}, NS {NS}", flush=True)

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

# ---------------- streams: whole card (priority) + partition reference (green contexts, groups 0-4 / 5..15)
S_DEC = torch.cuda.Stream(priority=-1); S_PRE = torch.cuda.Stream(priority=0)
try:
    print(f"stream priorities: dec {S_DEC.priority} pre {S_PRE.priority} (range {torch.cuda.Stream.priority_range()})", flush=True)
except Exception as ex:
    print(f"stream priorities: (not printable: {ex!r})", flush=True)
def smids_of(s, grid=4 * 132):
    o = torch.full((grid,), -1, dtype=torch.int32, device=dev); yk.yk_smids(sp(s), grid, vp(o)); torch.cuda.synchronize()
    return sorted(set(o.cpu().tolist()) - {-1})
gd = list(range(5)); rc = None
for ng in (15, 16, 17):
    gp = list(range(5, ng + 1)); A_ = (ctypes.c_int * len(gp))(*gp); B_ = (ctypes.c_int * len(gd))(*gd)
    out = (ctypes.c_ulonglong * 2)(); sms = (ctypes.c_int * 2)()
    rc = gclib.vp_gc_streams(A_, len(gp), B_, len(gd), out, sms)
    if rc == 0: break
if rc != 0: print(f"STOP: green context failed rc {rc}", flush=True); sys.exit(6)
S_Dg = ExternalStream(stream_ptr=out[1], device=dev); S_Pg = ExternalStream(stream_ptr=out[0], device=dev)
pinfo = dict(kind="partition", whole_dec=len(smids_of(S_DEC)), whole_pre=len(smids_of(S_PRE)), ref_dec=smids_of(S_Dg),
             ref_pre_n=len(smids_of(S_Pg)), nsd=int(sms[1]), nsp=int(sms[0]))
print(f"streams: whole-card dec sees {pinfo['whole_dec']} SM, pre {pinfo['whole_pre']} SM; ref partition dec {pinfo['nsd']} SM "
      f"{pinfo['ref_dec']}, pre {pinfo['nsp']} SM", flush=True)
emit(pinfo)
sink = torch.zeros(64, dtype=torch.int32, device=dev); fsink = torch.zeros(4096, dtype=torch.float32, device=dev)
gen = torch.Generator(device=dev); gen.manual_seed(7)
MAXS = 40000
pb_v = torch.zeros(4 * MAXS + 8, dtype=torch.int64, device=dev); pb_l = torch.zeros(4 * 4096, dtype=torch.int64, device=dev)
cbuf = torch.zeros(2 * MAXS + 8, dtype=torch.int64, device=dev)
NREP = yk.yk_nrep(); ctrl = torch.zeros(NREP * 32 + 32, dtype=torch.int32, device=dev)   # replicated control word v = q ns (0 = off); seq at [NREP*32]
obs = torch.zeros(MAXE * NS, dtype=torch.int64, device=dev); wlog = torch.zeros(MAXE, dtype=torch.int64, device=dev)
SEQ = [0]
def probe(s, buf, i): yk.yk_probe(sp(s), vp(buf), i)
def set_q(q_ns, s):
    pass                                                                    # (layout v2: q travels in the control word itself)
def flag(s, v):
    SEQ[0] += 1; yk.yk_flag(sp(s), vp(ctrl), ctypes.c_uint(v), ctypes.c_uint(SEQ[0]), vp(wlog))

# ---------------- kernels / models
SB = 256 << 20; sbuf = torch.empty(SB, dtype=torch.uint8, device=dev).fill_(3)
PSB = 1 << 30; psbuf = torch.empty(PSB, dtype=torch.uint8, device=dev).fill_(5)
DSB = 1 << 30; dsbuf = torch.empty(DSB, dtype=torch.uint8, device=dev).fill_(7)
SPIN = [20000]
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
set_global_server_args_for_scheduler(ServerArgs(model_path=os.environ.get("X2_MODEL", "/work/<user>/models/Qwen3-30B-A3B-Instruct-2507-FP8")))
from sglang.srt.layers.moe.moe_runner import MoeRunnerConfig
from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import fused_moe
from sglang.srt.layers.moe.topk import StandardTopKOutput
E, H, I, TOP = 128, 2048, 768, 8
HQ, HK, D = 32, 4, 128
mcfg = MoeRunnerConfig(inplace=True)
def moe_w():
    w1 = (torch.randn(E, 2 * I, H, device=dev) * 0.05).to(torch.float8_e4m3fn); w2 = (torch.randn(E, H, I, device=dev) * 0.05).to(torch.float8_e4m3fn)
    s1 = torch.rand(E, 2 * I // 128, H // 128, device=dev) * 0.01; s2 = torch.rand(E, H // 128, I // 128, device=dev) * 0.01
    return w1, w2, s1, s2
# victims on a given stream (functions take the stream so the same kernel can run on S_DEC, S_PRE or S_Dg)
VF, VB = {}, {}
VF["spin"] = lambda s: yk.yk_spin(sp(s), 40, SPIN[0], vp(fsink)); VB["spin"] = None
VF["s8x4"] = lambda s: yk.yk_stream_u(sp(s), 4, NBD, vp(sbuf), ctypes.c_size_t(SB), vp(sink)); VB["s8x4"] = SB
PG, CTX, BS = 256, 2048, 128
npg = CTX // PG; NPAGES = BS * npg + 8
kc = torch.randn(NPAGES, PG, HK, D, device=dev, dtype=torch.bfloat16, generator=gen); vc = torch.randn_like(kc)
ptab = torch.randperm(NPAGES - 8, device=dev, generator=gen).to(torch.int32).view(BS, npg).contiguous()
sl = torch.full((BS,), CTX, device=dev, dtype=torch.int32)
qd = torch.randn(BS, HQ, D, device=dev, dtype=torch.bfloat16, generator=gen)
try:
    from x3_v6py import V6
    k6 = V6(BS, HQ, D, 1, 1402, dev, 1, 0)
    VF["v6_128"] = lambda s: k6(qd, kc, vc, ptab, sl, D ** -0.5); VB["v6_128"] = BS * CTX * HK * D * 2 * 2
except Exception as ex:
    print(f"v6 setup FAILED {ex!r}", flush=True)
try:
    WD = moe_w()
    try:
        tkd = torch.load(os.environ.get("VP_X4_TOPK", "/work/<user>/vp/pqf_846929/topk/topk_ids_layer3_idx0.pt")).to(dev)[:BS].to(torch.int32); rsrc = "dump"
    except Exception as ex:
        tkd = torch.stack([torch.randperm(E, device=dev, generator=gen)[:TOP] for _ in range(BS)]).to(torch.int32); rsrc = f"uniform ({ex!r})"
    nexp = int(torch.unique(tkd).numel()); print(f"decode routing: {rsrc}, {nexp} distinct experts", flush=True)
    rd = StandardTopKOutput(topk_weights=torch.full((BS, TOP), 1 / TOP, device=dev), topk_ids=tkd.contiguous(), router_logits=torch.zeros(BS, E, device=dev))
    xd0 = torch.randn(BS, H, device=dev, dtype=torch.bfloat16); xd = xd0.clone()
    def moe_dec(s):
        xd.copy_(xd0)
        fused_moe(xd, WD[0], WD[1], rd, moe_runner_config=mcfg, use_fp8_w8a8=True, w1_scale=WD[2], w2_scale=WD[3], block_shape=[128, 128])
    VF["moe_128"] = moe_dec; VB["moe_128"] = nexp * 3 * I * H
except Exception as ex:
    print(f"moe setup FAILED {ex!r}", flush=True)
WP = moe_w()
tkp = torch.stack([torch.randperm(E, device=dev, generator=gen)[:TOP] for _ in range(2048)]).to(torch.int32)
rp = StandardTopKOutput(topk_weights=torch.full((2048, TOP), 1 / TOP, device=dev), topk_ids=tkp, router_logits=torch.zeros(2048, E, device=dev))
xp0 = torch.randn(2048, H, device=dev, dtype=torch.bfloat16); xp = xp0.clone()
def pmoe_call(s=None):
    xp.copy_(xp0)
    fused_moe(xp, WP[0], WP[1], rp, moe_runner_config=mcfg, use_fp8_w8a8=True, w1_scale=WP[2], w2_scale=WP[3], block_shape=[128, 128])
def rl(s, nb, buf, nbytes, cap): return lambda: yk.yk_rl(sp(s), nb, vp(buf), ctypes.c_size_t(nbytes), ctypes.c_float(cap), vp(sink))
def rlf(s): return lambda: yk.yk_rlf(sp(s), NBP, vp(psbuf), ctypes.c_size_t(PSB), vp(ctrl), vp(obs), NS, vp(sink))
def rlb(s, pmask): return lambda: yk.yk_rlb(sp(s), NBP, vp(psbuf), ctypes.c_size_t(PSB), vp(ctrl), ctypes.c_uint(pmask), vp(obs), NS, vp(sink))
def gapped(fn, s, gap_us):
    cyc = int(gap_us * 1980)
    def g():
        fn()
        with torch.cuda.stream(s): torch.cuda._sleep(cyc)
    return g
VF["pmoe"] = pmoe_call; VB["pmoe"] = None                                   # prefill-type victims (reverse direction)
VF["pstr"] = lambda s: yk.yk_rl(sp(s), NBP, vp(psbuf), ctypes.c_size_t(PSB), ctypes.c_float(0.0), vp(sink)); VB["pstr"] = PSB

def tcall(fn, s, n=3):
    with torch.cuda.stream(s):
        fn(); fn(); torch.cuda.synchronize()
        e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
        e0.record(s)
        for _ in range(n): fn()
        e1.record(s); torch.cuda.synchronize()
    return e0.elapsed_time(e1) / n
with torch.cuda.stream(S_DEC):
    for _ in range(3): VF["spin"](S_DEC)
torch.cuda.synchronize()
SPIN[0] = max(1000, int(SPIN[0] * 200.0 / (tcall(lambda: VF["spin"](S_DEC), S_DEC) * 1e3)))
print(f"spin iters {SPIN[0]}", flush=True)
VG, VK = {}, {}
def vgraph(nm, s, key):
    fn = VF[nm]; tc = tcall(lambda: fn(s), s, 4); k = max(1, round(1.5 / tc))
    with torch.cuda.stream(s):
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            for _ in range(k): fn(s)
        torch.cuda.synchronize(); g.replay(); torch.cuda.synchronize()
    VG[key] = g; VK[key] = k
    extra = f", {VB[nm] / (tc * 1e-3) / 1e9:.0f} GB/s eager" if VB.get(nm) else ""
    print(f"victim {key}: graph of {k} calls (eager {tc * 1e3:.1f} us{extra})", flush=True)
for nm in ("spin", "s8x4", "v6_128", "moe_128"):
    if nm in VF: vgraph(nm, S_DEC, nm)
vgraph("s8x4", S_Dg, "s8x4@ref")
CLK_IT = 200000

# ====================================================================================================================================
# interference decomposition (new)
import math
yd = ctypes.CDLL(os.environ["YD_LIB"])
DECSECS = float(os.environ.get("DEC_SECS", "0.15" if SMOKE else "0.4"))
NEVP = int(os.environ.get("DEC_NEV", "10" if SMOKE else "40"))
DREPS = int(os.environ.get("DEC_REPS", "1" if SMOKE else "3"))
fout = torch.zeros(1 << 16, dtype=torch.float32, device=dev)
L2B = 16 << 20; l2buf = torch.empty(L2B, dtype=torch.uint8, device=dev).fill_(9)
U = lambda x: ctypes.c_ulonglong(int(x))
yc = ctypes.CDLL(os.environ["YC_LIB"]); rc_init = yc.yc_init()
attr = {}
for w, nm in enumerate(("rlv_max", "rlv_dsm", "occv_max", "occv_dsm")):
    vals = (ctypes.c_int * 4)(); e = yc.yc_get(w, vals); attr[nm] = dict(rc=e, carveout=vals[0], static_smem=vals[1], regs=vals[2], maxdyn=vals[3])
print(f"carveout init rc {rc_init} attrs {attr}", flush=True)
OCC = (736, 256, 237_000); NBM = 264
PF = {}
PF["inf"] = lambda: yk.yk_rl(sp(S_PRE), NBP, vp(psbuf), ctypes.c_size_t(PSB), ctypes.c_float(0.0), vp(sink))
PF["meml"] = lambda: yk.yk_rl(sp(S_PRE), NBM, vp(psbuf), ctypes.c_size_t(PSB), ctypes.c_float(0.0), vp(sink))
PF["occ_str"] = lambda: yd.yd_occ(sp(S_PRE), OCC[0], OCC[1], 0, U(OCC[2]))
for v, sfx in ((1, "max"), (2, "dsm")):
    PF[f"inf_{sfx}"] = (lambda v=v: yc.yc_rl(sp(S_PRE), v, NBP, vp(psbuf), ctypes.c_size_t(PSB), vp(sink)))
    PF[f"meml_{sfx}"] = (lambda v=v: yc.yc_rl(sp(S_PRE), v, NBM, vp(psbuf), ctypes.c_size_t(PSB), vp(sink)))
    PF[f"occ_str_{sfx}"] = (lambda v=v: yc.yc_occ(sp(S_PRE), v, OCC[0], OCC[1], U(OCC[2])))
cal = dict(rc_init=rc_init, attr=attr)
for nm in ("inf", "inf_max", "inf_dsm", "meml", "meml_max", "meml_dsm"):
    cal[f"{nm}_GBs"] = round(PSB / (tcall(PF[nm], S_PRE, 3) * 1e-3) / 1e9)
PG_ = {}
for nm, fn in PF.items():
    tc = tcall(fn, S_PRE, 3); k = max(1, round(1.0 / tc))
    with torch.cuda.stream(S_PRE):
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=S_PRE):
            for _ in range(k): fn()
    torch.cuda.synchronize(); PG_[nm] = (g, k, tc)
    cal[f"{nm}_call_ms"] = round(tc, 4); cal[f"{nm}_k"] = k
print("dec calibration: " + json.dumps(cal), flush=True)
VALONE = {}
for v in ("s8x4", "v6_128", "moe_128"):
    ts = []
    for _ in range(8):
        with torch.cuda.stream(S_DEC):
            e0 = torch.cuda.Event(enable_timing=True); e0.record(S_DEC); VG[v].replay(); e1 = torch.cuda.Event(enable_timing=True); e1.record(S_DEC)
        torch.cuda.synchronize(); ts.append(e0.elapsed_time(e1))
    VALONE[v] = statistics.median(ts[2:])
VFP = {"s8x4": (NBD, 256, 0, 73_000), "v6_128": (512, 160, 68_096, 100_000), "moe_128": (264, 128, 110 * 1024, 20_000)}
NB = 2 * 1024 * 1024; perm = torch.randperm(NB, device=dev, generator=gen).to(torch.int64)
chase = torch.zeros(NB * 32, dtype=torch.int32, device=dev); chase[perm * 32] = (torch.roll(perm, -1) * 32).to(torch.int32)
HOPS = 3000
tsb = torch.zeros(NEVP * 3 * 600 + 16, dtype=torch.int64, device=dev); stb = torch.zeros(NEVP + 4, dtype=torch.int64, device=dev)
cbo = torch.zeros(64, dtype=torch.int64, device=dev)
emit(dict(kind="deccal", cal=cal, victims_alone_ms=VALONE, vfp=VFP, hops=HOPS, secs=DECSECS, nev=NEVP))

class Press:
    def __init__(self, nm): self.nm = nm; self.q = collections.deque()
    def top(self):
        if self.nm == "none": return
        while self.q and self.q[0].query(): self.q.popleft()
        while len(self.q) < 2:
            with torch.cuda.stream(S_PRE):
                PG_[self.nm][0].replay(); e = torch.cuda.Event(); e.record(S_PRE)
            self.q.append(e)
import collections
def run_victim(p, v, secs):
    vg = VG[v]; qv = collections.deque(); dur = []
    torch.cuda.synchronize()
    with torch.cuda.stream(S_DEC):
        last = torch.cuda.Event(enable_timing=True); last.record(S_DEC)
    p.top(); time.sleep(0.003); t0 = time.perf_counter()
    while time.perf_counter() - t0 < secs:
        p.top()
        while len(qv) < 2:
            with torch.cuda.stream(S_DEC):
                vg.replay(); e = torch.cuda.Event(enable_timing=True); e.record(S_DEC)
            qv.append(e)
        while qv and qv[0].query():
            e = qv.popleft(); dur.append(last.elapsed_time(e)); last = e
        time.sleep(0.0002)
    torch.cuda.synchronize()
    d = dur[2:] if len(dur) > 4 else dur
    return dict(T=VALONE[v] / statistics.mean(d), n=len(d), ms_med=statistics.median(d))
def run_probe(p, v):
    g, t, sm, du = VFP[v]; rows = []
    p.top(); time.sleep(0.003); rng = random.Random(hash((p.nm, v)) & 0xffff)
    for i in range(NEVP):
        p.top()
        with torch.cuda.stream(S_DEC):
            yd.yd_stamp(sp(S_DEC), vp(stb), i)
            rc = yd.yd_tprobe(sp(S_DEC), g, t, sm, ctypes.c_void_p(tsb.data_ptr() + 8 * 3 * g * i), U(du))
            e = torch.cuda.Event(); e.record(S_DEC)
        while not e.query(): p.top(); time.sleep(0.00005)
        time.sleep(rng.uniform(100e-6, 400e-6))
    torch.cuda.synchronize()
    st_ = stb[:NEVP].cpu().tolist(); tb = tsb[:NEVP * 3 * g].view(NEVP, g, 3).cpu()
    for i in range(NEVP):
        s0 = tb[i, :, 0].tolist(); s1 = tb[i, :, 1].tolist(); s0s = sorted(s0)
        rows.append(dict(first=(s0s[0] - st_[i]) / 1e3, med=(s0s[len(s0s) // 2] - st_[i]) / 1e3, last=(s0s[-1] - st_[i]) / 1e3,
                         end=(max(s1) - st_[i]) / 1e3, blk=statistics.median([b - a for a, b in zip(s0, s1)]) / 1e3))
    return dict(rc=rc, **{k: statistics.median([r[k] for r in rows]) for k in ("first", "med", "last", "end", "blk")},
                last_p90=sorted(r["last"] for r in rows)[int(0.9 * (len(rows) - 1))])
def run_chase_clk(p):
    p.top(); time.sleep(0.003); ns = []; mhz = []
    for i in range(5):
        p.top()
        with torch.cuda.stream(S_DEC):
            yd.yd_chase(sp(S_DEC), vp(chase), HOPS, vp(cbo), 0); e = torch.cuda.Event(); e.record(S_DEC)
        while not e.query(): p.top(); time.sleep(0.00005)
        ns.append(cbo[0].item() / HOPS)
        with torch.cuda.stream(S_DEC):
            yk.yk_clk(sp(S_DEC), CLK_IT, vp(cbo), 1); e = torch.cuda.Event(); e.record(S_DEC)
        while not e.query(): p.top(); time.sleep(0.00005)
        mhz.append(cbo[3].item() / max(1, cbo[2].item()) * 1e3)
    torch.cuda.synchronize()
    return dict(chase_ns=statistics.median(ns), clk_MHz=statistics.median(mhz))

# gate (as G1/G1b/G2): partition-reference s8x4 alone
ts = []
for _ in range(10):
    with torch.cuda.stream(S_Dg):
        e0 = torch.cuda.Event(enable_timing=True); e0.record(S_Dg); VG["s8x4@ref"].replay(); e1 = torch.cuda.Event(enable_timing=True); e1.record(S_Dg)
    torch.cuda.synchronize(); ts.append(e0.elapsed_time(e1))
gbs = VB["s8x4"] * VK["s8x4@ref"] / (statistics.median(ts[2:]) * 1e-3) / 1e9; ok = abs(gbs / ANCHOR - 1) <= 0.15
emit(dict(kind="gate", s8x4_ref_GBs=round(gbs), anchor=ANCHOR, ok=ok, smoke=SMOKE))
print(f"gate: partition s8x4 {gbs:.0f} GB/s (anchor {ANCHOR:.0f}, {gbs / ANCHOR - 1:+.1%}) -> ok {ok}", flush=True)
if not ok and not SMOKE: print("STOP: gate failed (pre-registered)", flush=True); sys.exit(5)
try:                                                                        # instrument self-test before the arms (smoke 971373)
    p0 = Press("none")
    for v in ("s8x4", "v6_128", "moe_128"): run_probe(p0, v)
    run_chase_clk(p0); torch.cuda.synchronize(); print("instrument self-test ok", flush=True)
except Exception as ex:
    print(f"STOP: instrument self-test FAILED {ex!r}", flush=True); sys.exit(7)
PRESS = ["none", "occ_str", "occ_str_max", "occ_str_dsm", "meml", "meml_max", "meml_dsm", "inf", "inf_max", "inf_dsm"]
def one_pass(rep, stage, secs, nev):
    global NEVP
    NEVP = nev; out = {}
    order = PRESS[:]; random.Random(rep * 13 + 7).shuffle(order)
    print(f"== {stage} rep {rep} {time.strftime('%T')} ({el()})", flush=True)
    for pn in order:
        if time.time() - T_START > BUDGET: print(f"budget: skip {pn}", flush=True); continue
        try:
            p = Press(pn); t0 = time.time()
            res = dict(kind="dec", stage=stage, rep=rep, press=pn)
            for v in ("s8x4", "v6_128", "moe_128"): res[f"T_{v}"] = run_victim(p, v, secs)
            for v in ("s8x4", "v6_128", "moe_128"): res[f"probe_{v}"] = run_probe(p, v)
            res.update(run_chase_clk(p))
            sm = smi_window(t0, time.time()); res.update(smi_MHz=sm["smi_MHz"], reasons=sm["reasons"])
            if stage == "formal": emit(res)
            else: emit(dict(res, kind="smoke"))
            out[pn] = res
            print(f"   {pn:12s} " + " ".join(f"{v} {res['T_' + v]['T']:.3f}" for v in ("s8x4", "v6_128", "moe_128"))
                  + " | wait med(us) " + " ".join(f"{res['probe_' + v]['med']:.0f}" for v in ("s8x4", "v6_128", "moe_128"))
                  + f" | chase {res['chase_ns']:.0f} ns clk {res['clk_MHz']:.0f}", flush=True)
        except Exception as ex:
            print(f"press {pn} FAILED {ex!r}", flush=True)
    return out
# stage 1: in-job smoke with pre-registered automatic stop checks
sm = one_pass(0, "smoke", 0.15, 10)
bad = []
if rc_init != 0: bad.append(f"cudaFuncSetAttribute rc {rc_init}")
if any(a["rc"] for a in attr.values()): bad.append("cudaFuncGetAttributes failed")
if attr["rlv_max"]["carveout"] != 100 or attr["occv_max"]["carveout"] != 100: bad.append("carveout attribute not 100 on read-back")
if len(sm) != len(PRESS): bad.append(f"only {len(sm)} of {len(PRESS)} pressurers ran")
for b in ("inf", "meml"):
    for sfx in ("max", "dsm"):
        r = cal[f"{b}_{sfx}_GBs"] / cal[f"{b}_GBs"]
        if abs(r - 1) > 0.05: bad.append(f"{b}_{sfx} rate {r:.3f} x base (> 5 %)")
emit(dict(kind="smokecheck", bad=bad))
print(f"smoke checks: {'PASS' if not bad else 'FAIL ' + '; '.join(bad)}", flush=True)
if bad: print("STOP: stage-1 smoke check failed (pre-registered)", flush=True); sys.exit(8)
for rep in range(DREPS): one_pass(rep, "formal", DECSECS, int(os.environ.get("DEC_NEV", "40")))
print(f"cv done {el()}", flush=True)
