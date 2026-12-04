"""yld_bwa2.py -- BWA G1b (2026-12-04 night): find the equal-value optimum cap in the WHOLE-CARD configuration, separate the
mechanism, and check the origin overhead of the off-critical-path flag kernel (k_rlb). Pre-registration: pd/MEASURE.md
"BWA G1b". Copied from yld_bwa.py (job 970667), which is not modified. Victims on S_DEC {s8x4, v6_128, moe_128, spin}; loads on S_PRE:
  stream caps  : inf, c4000, c3500, c3000, c2500, c2000, c1500 (yk_rl, 736 blocks = smooth token bucket)
  bursty       : z3000, z2000 = unpaced yk_rl call + idle gap (torch.cuda._sleep) with the same average rate alone (load blocks leave the
                 SMs during the gap)
  half CTAs    : hinf, h3000 = yk_rl with 368 blocks (unpaced / paced 3000)
  pmoe paced   : pmoe, pm85, pm70, pm55, pm40 = pmoe calls + idle gap to 85/70/55/40 % of its alone rate (pmoe has no token bucket)
  gated        : gb1800 (k_rlb, flag set around each victim graph) and g1800 (k_rlf, as 970667) with victim s8x4
  overhead     : plain, c99k, f0 (k_rlf flag 0), b1 (k_rlb poll every iteration, flag 0), b8 (poll every 8th), b8on (poll 8, flag at cap
                 99,000), ROUNDS rounds per rep. latency: k_rlb poll 8 at cap 1800.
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

# ---------------- loads (graphs ~8 ms)
L, LS, LB, LMETA, GRAPH, GMS, PCALL = {}, {}, {}, {}, {}, {}, {}
def add_load(name, fn, s, nbytes, meta):
    L[name] = fn; LS[name] = s; LB[name] = nbytes; LMETA[name] = meta
def calib(s, nb, buf, nbytes, c):
    """G1b: damped fixed-point iteration (smoke 970806: one step gave c4000 -> 3116 alone, 22 % off, near the bucket's ceiling)."""
    meas = lambda nm: nbytes / (tcall(rl(s, nb, buf, nbytes, nm), s, 5) * 1e-3) / 1e9
    a1 = meas(c); nom = c; ach = a1
    for _ in range(8):
        if abs(ach / c - 1) <= 0.02: break
        nom = nom * (c / ach) ** 0.7; ach = meas(nom)
    return nom, round(a1), round(ach)
add_load("inf", rl(S_PRE, NBP, psbuf, PSB, 0.0), S_PRE, PSB, dict(side="pre", nominal=0.0))
NOM = {}
for c in CAPS:
    nom, a1, a2 = calib(S_PRE, NBP, psbuf, PSB, c); NOM[c] = nom
    add_load(f"c{int(c):04d}", rl(S_PRE, NBP, psbuf, PSB, nom), S_PRE, PSB, dict(side="pre", target=c, first=a1, nominal=round(nom, 1), achieved=a2))
    print(f"cap c{int(c):04d}: target {c:.0f}, first {a1} -> nominal {nom:.0f} -> {a2} GB/s alone", flush=True)
add_load("pmoe", pmoe_call, S_PRE, W_BYTES, dict(side="pre"))
t_inf = tcall(rl(S_PRE, NBP, psbuf, PSB, 0.0), S_PRE); r_inf = PSB / (t_inf * 1e-3) / 1e9
for c in (3000.0, 2000.0):                                                  # bursty: unpaced call + gap, same average rate alone
    gap = t_inf * 1e3 * (r_inf / c - 1.0); fz = gapped(rl(S_PRE, NBP, psbuf, PSB, 0.0), S_PRE, gap)
    ach = PSB / (tcall(fz, S_PRE) * 1e-3) / 1e9; gap *= ach / c; fz = gapped(rl(S_PRE, NBP, psbuf, PSB, 0.0), S_PRE, gap)
    ach2 = PSB / (tcall(fz, S_PRE) * 1e-3) / 1e9
    add_load(f"z{int(c):04d}", fz, S_PRE, PSB, dict(side="pre", target=c, gap_us=round(gap, 1), achieved=round(ach2)))
    print(f"bursty z{int(c):04d}: gap {gap:.0f} us -> {ach2:.0f} GB/s alone", flush=True)
NBH = NBP // 2
add_load("hinf", rl(S_PRE, NBH, psbuf, PSB, 0.0), S_PRE, PSB, dict(side="pre", nominal=0.0, blocks=NBH))
nom, a1, a2 = calib(S_PRE, NBH, psbuf, PSB, 3000.0)
add_load("h3000", rl(S_PRE, NBH, psbuf, PSB, nom), S_PRE, PSB, dict(side="pre", target=3000.0, nominal=round(nom, 1), achieved=a2, blocks=NBH))
print(f"half h3000: nominal {nom:.0f} -> {a2} GB/s alone (368 blocks)", flush=True)
t_pm = tcall(pmoe_call, S_PRE)
for f_ in (85, 70, 55, 40):
    gap = t_pm * 1e3 * (100.0 / f_ - 1.0)
    add_load(f"pm{f_}", gapped(pmoe_call, S_PRE, gap), S_PRE, W_BYTES, dict(side="pre", frac=f_ / 100, gap_us=round(gap, 1)))
nom18 = NOM.get(1800.0) or calib(S_PRE, NBP, psbuf, PSB, 1800.0)[0]; NOM[1800.0] = nom18
q18 = yk.yk_rl_q_ns(NBP, ctypes.c_float(nom18))
add_load("g1800", rlf(S_PRE), S_PRE, PSB, dict(side="pre", gated=True, target=1800.0, nominal=round(nom18, 1), q_ns=q18))
add_load("gb1800", rlb(S_PRE, 7), S_PRE, PSB, dict(side="pre", gated=True, target=1800.0, nominal=round(nom18, 1), q_ns=q18))
add_load("c1800", rl(S_PRE, NBP, psbuf, PSB, nom18), S_PRE, PSB, dict(side="pre", target=1800.0, nominal=round(nom18, 1)))
set_q(0.0, S_PRE); torch.cuda.synchronize()
for name, fn in L.items():
    s = LS[name]
    if LMETA[name].get("gated"): set_q(LMETA[name]["q_ns"], s)
    tc = tcall(fn, s); k = max(1, round(8.0 / tc))
    with torch.cuda.stream(s):
        gph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gph, stream=s):
            for _ in range(k): fn()
        torch.cuda.synchronize(); gph.replay(); gph.replay(); torch.cuda.synchronize()
        e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
        e0.record(s)
        for _ in range(3): gph.replay()
        e1.record(s); torch.cuda.synchronize()
    GRAPH[name] = gph; GMS[name] = e0.elapsed_time(e1) / 3; PCALL[name] = (k, tc)
    LMETA[name].update(bytes_model=LB[name], alone_eager_us=round(tc * 1e3, 1), alone_eager_GBs=round(LB[name] / (tc * 1e-3) / 1e9),
                       graph_calls=k, graph_ms=round(GMS[name], 2))
    print(f"load {name}: call {tc * 1e3:.0f} us ({LB[name] / (tc * 1e-3) / 1e9:.0f} GB/s model bytes, alone eager), graph of {k} = {GMS[name]:.2f} ms", flush=True)
emit(dict(kind="loadcal", loads=LMETA, w_bytes=W_BYTES))

def arm(vname, lname, secs, rep, vstream=None, vkey=None):
    """victim vname (graph key vkey, on vstream) under bursty load lname; vname 'none' = load alone; lname 'none' = victim alone."""
    vstream = vstream or S_DEC; vkey = vkey or vname
    isclk = vname == "clk"
    gated = lname != "none" and LMETA[lname].get("gated", False)
    GQ = int(LMETA[lname]["q_ns"]) if lname != "none" and LMETA[lname].get("gated") else 0
    if vname == "none": fn = None
    elif isclk: fn = lambda i: yk.yk_clk(sp(vstream), CLK_IT, vp(cbuf), i)
    else: fn = lambda i: VG[vkey].replay()
    R = max(1, round(DUTY[0] / GMS[lname])) if lname != "none" else 0
    sL = LS.get(lname)
    samples, rev = [], []
    last = None; bev = None; off_until = 0.0; nb = 0
    torch.cuda.synchronize(); t0 = time.time(); t_end = t0 + secs
    while True:
        now = time.time()
        if lname != "none":
            if bev is None and now >= off_until and now < t_end and 2 * nb + 2 <= pb_l.numel() // 2:
                with torch.cuda.stream(sL):
                    probe(sL, pb_l, 2 * nb); e0 = torch.cuda.Event(enable_timing=True); e0.record(sL)
                    for _ in range(R): GRAPH[lname].replay()
                    e1 = torch.cuda.Event(enable_timing=True); e1.record(sL); probe(sL, pb_l, 2 * nb + 1)
                rev.append((e0, e1)); bev = e1; nb += 1
            elif bev is not None and bev.query():
                bev = None; off_until = time.time() + DUTY[1] / 1000.0
        if fn is not None and now < t_end and len(samples) < MAXS and (last is None or last.query()):
            i = len(samples)
            with torch.cuda.stream(vstream):
                probe(vstream, pb_v, 2 * i); torch.cuda._sleep(40000)
                if gated: flag(vstream, GQ)
                e0 = torch.cuda.Event(enable_timing=True); e0.record(vstream)
                fn(i)
                e1 = torch.cuda.Event(enable_timing=True); e1.record(vstream)
                if gated: flag(vstream, 0)
                probe(vstream, pb_v, 2 * i + 1)
            samples.append((e0, e1)); last = e1
        elif now >= t_end and bev is None:
            break
        elif fn is None:
            time.sleep(0.0002)
    torch.cuda.synchronize(); t1 = time.time()
    vlab = "none" if vname == "none" else (vkey if vname != "clk" else ("clk" if vstream is S_DEC else "clk@pre"))
    r = dict(kind="arm", victim=vlab, load=lname, rep=rep,
             duty=list(DUTY), secs=round(t1 - t0, 2))
    r.update(smi_window(t0 + 0.05, t1))
    B = []
    if lname != "none":
        P = pb_l[:4 * nb].view(-1, 2)[:, 0].cpu().tolist(); B = [(P[2 * b], P[2 * b + 1]) for b in range(nb)]
        bms = [x.elapsed_time(y) for x, y in rev]; pc = statistics.median(bms) / (R * PCALL[lname][0])
        r.update(n_burst=nb, burst_ms=round(statistics.median(bms), 2), pre_call_us=round(pc * 1e3, 1), R=R,
                 load_GBs_in_arm=round(LB[lname] / (pc * 1e-3) / 1e9))
    if fn is not None:
        n = len(samples); Pd = pb_v[:4 * n].view(-1, 2)[:, 0].cpu().tolist()
        us = [x.elapsed_time(y) * 1e3 / VK.get(vkey, 1) for x, y in samples]
        cyc = None
        if isclk:
            cb = cbuf[:2 * n].view(-1, 2).cpu().tolist(); us = [c[0] / 1e3 for c in cb]; cyc = [c[1] for c in cb]
        on, off = [], []
        for i in range(n):
            s0, s1 = Pd[2 * i], Pd[2 * i + 1]
            if any(bs <= s0 and s1 <= be for bs, be in B): on.append(i)
            elif all(s1 < bs or s0 > be for bs, be in B): off.append(i)
        def med(ix, arr=us): return statistics.median(arr[j] for j in ix) if ix else None
        allix = list(range(n))
        r.update(K=VK.get(vkey, 1), n=n, n_on=len(on), n_off=len(off), us_all=med(allix), us_on=med(on), us_off=med(off))
        if isclk:
            r.update(MHz_all=med(allix, cyc) / med(allix) if n else None, MHz_on=(med(on, cyc) / med(on)) if on else None)
        nb_ = VB.get(vkey.split("@")[0]) if not isclk else None
        if nb_:
            r.update(GBs_on=nb_ / med(on) / 1e3 if on else None, GBs_off=nb_ / med(off) / 1e3 if off else None, GBs_all=nb_ / med(allix) / 1e3)
    return r

def overhead_rounds(rep):
    """(c): alone on S_PRE, ROUNDS rounds x {plain, c99k, f0, f1}, graph of ~8 ms each, random order per round."""
    fns = {"plain": rl(S_PRE, NBP, psbuf, PSB, 0.0), "c99k": rl(S_PRE, NBP, psbuf, PSB, 99000.0), "f0": rlf(S_PRE),
           "b1": rlb(S_PRE, 0), "b8": rlb(S_PRE, 7), "b8on": rlb(S_PRE, 7), "b64": rlb(S_PRE, 63)}
    ON = ("b8on",)
    q99 = yk.yk_rl_q_ns(NBP, ctypes.c_float(99000.0))
    G = {}
    for nm, fn in fns.items():
        flag(S_PRE, int(q99) if nm in ON else 0)
        k = 30
        with torch.cuda.stream(S_PRE):
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=S_PRE):
                for _ in range(k): fn()
        torch.cuda.synchronize(); G[nm] = (g, k)
    res = {nm: [] for nm in fns}
    rr = random.Random(rep * 7 + 3)
    for rd_ in range(ROUNDS):
        order = list(fns); rr.shuffle(order)
        for nm in order:
            g, k = G[nm]
            with torch.cuda.stream(S_PRE):
                flag(S_PRE, int(q99) if nm in ON else 0)
                g.replay()
                e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
                e0.record(S_PRE); g.replay(); e1.record(S_PRE)
            torch.cuda.synchronize(); res[nm].append(e0.elapsed_time(e1) / k * 1e3)
    flag(S_PRE, 0)
    torch.cuda.synchronize()
    emit(dict(kind="overhead", rep=rep, rounds=ROUNDS, us_per_call=res, q99_ns=q99))

def latency_arm(cap, rep):
    """(d): yk_rlf at nominal cap runs back to back on S_PRE; S_DEC issues NEV set/clear pairs ~150 us apart."""
    nom = NOM.get(cap) or calib(S_PRE, NBP, psbuf, PSB, cap)[0]; q = yk.yk_rl_q_ns(NBP, ctypes.c_float(nom))
    flag(S_PRE, 0)
    obs.zero_(); wlog.zero_(); torch.cuda.synchronize()
    SEQ[0] = 0
    g = GRAPH["gb1800"]                                                         # k_rlb poll 8 graph (q from the control word)
    nrep = max(2, int((NEV * 2 * 0.17 + 10) / GMS["gb1800"]) + 2)
    with torch.cuda.stream(S_PRE):
        pe0 = torch.cuda.Event(enable_timing=True); pe0.record(S_PRE)
        for _ in range(nrep): g.replay()
        pe1 = torch.cuda.Event(enable_timing=True); pe1.record(S_PRE)
    with torch.cuda.stream(S_DEC):
        torch.cuda._sleep(2_000_000)                                            # let the pressurer get going
        for _ in range(min(NEV, MAXE // 2 - 1)):
            flag(S_DEC, int(q)); torch.cuda._sleep(300_000); flag(S_DEC, 0); torch.cuda._sleep(300_000)
    torch.cuda.synchronize()
    nseq = SEQ[0]
    O = obs.view(MAXE, NS).cpu().tolist(); Wl = wlog.cpu().tolist()
    lat = {"set": [], "clear": []}; cover = []
    for sq in range(1, nseq + 1):
        kind = "set" if sq % 2 == 1 else "clear"; tw = Wl[sq % MAXE]
        row = [o - tw for o in O[sq % MAXE] if o > 0]
        cover.append(len(row))
        lat[kind].extend(row)
    def pct(x, p):
        x = sorted(x); return x[min(len(x) - 1, int(p * len(x)))] if x else None
    r = dict(kind="latency", rep=rep, cap=cap, nominal=round(nom, 1), q_ns=q, nev=nseq, ns=NS, pressurer_ms=round(pe0.elapsed_time(pe1), 2),
             cover_med=statistics.median(cover) if cover else 0)
    for k_, v in lat.items():
        neg = sum(1 for x in v if x < 0)
        r[k_] = dict(n=len(v), neg=neg, p50=pct(v, 0.5), p90=pct(v, 0.9), p99=pct(v, 0.99), max=max(v) if v else None)
    flag(S_PRE, 0)
    torch.cuda.synchronize()
    return r

# ======================================================================================================================
# G2 (2026-12-05): the v4.1 controller running ON THE GPU (BWA_PLAN §4; pre-registration pd/MEASURE.md "BWA G2").
# Everything above is copied from yld_bwa2.py (970823), unchanged; below replaces its arm loops.
# Both streams are kept continuously busy (victim graph on S_DEC, pressurer chunk graphs ~1 ms alone on S_PRE, 2 in flight each);
# every WIN_MS of host time the controller gets the window's measured T_victim (alone chunk time / mean chunk time) and T_load
# (bytes / time of the window's pressurer chunks / the family's unpaced alone rate) and picks the rung for the chunks it launches
# next ("launch-time selection": rung 0 = the plain unpaced kernel, no pacing code).
import collections, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bwa_ctrl import ES41, Beaver
WIN_MS = float(os.environ.get("G2_WIN_MS", "10"))
G2_SECS = float(os.environ.get("G2_SECS", "0.4" if SMOKE else "2.0"))
G2_FIX = float(os.environ.get("G2_FIX", "0.15" if SMOKE else "0.6"))
G2_REPS = int(os.environ.get("G2_REPS", "1" if SMOKE else "2"))
SLO_X = float(os.environ.get("G2_SLO_X", "2.0"))              # victim SLO = SLO_X x its alone chunk time (feedback cell)
# G2 rerun (2026-12-05, pre-registration "BWA G2 rerun"): defaults reproduce 970963 (v4.1, old harness).
G2_CTRL = os.environ.get("G2_CTRL", "v41")                      # v41 | v42e (bwa_ctrl options: capped budget, jump, cool, lag, lossmem)
G2_EPS = float(os.environ.get("G2_EPS", "0.001"))
G2_V2 = os.environ.get("G2_V2", "0") == "1"                      # harness v2: T_l from every completed pressurer chunk (no None windows
                                                                 # after a rung change); fb latency EMA seeded by the first measured window;
                                                                 # windows longer than 3 x WIN (host stall) and the one after are flagged
                                                                 # stall (rec[9] = 1) and not shown to the controller
from bwa_ctrl import VERSIONS
CTRL_OPTS = VERSIONS[G2_CTRL]
G2_ARMS = [a for a in os.environ.get("G2_ARMS", "").split(",") if a]     # ablation run: these controller versions instead of {v41-slot, beaver}
G2_NO_OVH = os.environ.get("G2_NO_OVH", "0") == "1"
FAM = {"stream": ["inf"] + [f"c{int(c):04d}" for c in CAPS], "pmoe": ["pmoe", "pm85", "pm70", "pm55", "pm40"]}
CH = {}
for fam, lad in FAM.items():
    for nm in lad:
        fn = L[nm]; tc = tcall(fn, S_PRE); k = max(1, round(1.0 / tc))
        with torch.cuda.stream(S_PRE):
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=S_PRE):
                for _ in range(k): fn()
        torch.cuda.synchronize()
        ts = []
        for _ in range(6):
            with torch.cuda.stream(S_PRE):
                e0 = torch.cuda.Event(enable_timing=True); e0.record(S_PRE); g.replay(); e1 = torch.cuda.Event(enable_timing=True); e1.record(S_PRE)
            torch.cuda.synchronize(); ts.append(e0.elapsed_time(e1))
        CH[nm] = dict(g=g, k=k, bytes=LB[nm] * k, alone_ms=statistics.median(ts[1:]))
        print(f"chunk {nm}: {k} calls, alone {CH[nm]['alone_ms']:.3f} ms, {CH[nm]['bytes'] / CH[nm]['alone_ms'] / 1e6:.0f} GB/s (model bytes)", flush=True)
RATE0 = {fam: CH[lad[0]]["bytes"] / CH[lad[0]]["alone_ms"] for fam, lad in FAM.items()}
VAL = {}
for v in ("s8x4", "v6_128", "moe_128"):
    ts = []
    for _ in range(8):
        with torch.cuda.stream(S_DEC):
            e0 = torch.cuda.Event(enable_timing=True); e0.record(S_DEC); VG[v].replay(); e1 = torch.cuda.Event(enable_timing=True); e1.record(S_DEC)
        torch.cuda.synchronize(); ts.append(e0.elapsed_time(e1))
    VAL[v] = statistics.median(ts[2:]); print(f"victim {v}: chunk alone {VAL[v]:.3f} ms", flush=True)
emit(dict(kind="g2cfg", ctrl=G2_CTRL, eps=G2_EPS, v2=G2_V2, opts=CTRL_OPTS, arms={a: VERSIONS[a] for a in G2_ARMS}))
print(f"g2 config: controller {G2_CTRL} eps {G2_EPS} harness v2 {G2_V2} {CTRL_OPTS} arms {G2_ARMS}", flush=True)
emit(dict(kind="g2cal", chunks={k: dict(k=v["k"], bytes=v["bytes"], alone_ms=v["alone_ms"]) for k, v in CH.items()}, victims=VAL,
          win_ms=WIN_MS, secs=G2_SECS, fix=G2_FIX, slo_x=SLO_X))

def wtraj(kind):
    if kind == "eq": return lambda t, st_: (1.0, 1.0)
    if kind == "Dhi": return lambda t, st_: (1.0, 0.2)
    if kind == "Phi": return lambda t, st_: (0.2, 1.0)
    if kind == "sw200": return lambda t, st_: ((1.0, 0.2) if int(t // 200.0) % 2 == 0 else (0.2, 1.0))
    if kind == "fb": return lambda t, st_: (st_["lat_ema"] / st_["slo"], 1.0)        # w = latency / SLO (victim), 1 (pressurer)
    raise ValueError(kind)

def g2run(v, fam, ctrl_kind, wkind, secs, sig=0.02, fixed=None):
    """one continuous run; returns per-window records [t_ms, rung, w_v, w_l, T_v, T_l, n_v, n_l, victim chunk ms list]."""
    lad = FAM[fam]; n = len(lad); vg = VG[v]; va = VAL[v]; r0 = RATE0[fam]
    if ctrl_kind == "v41": ctrl = ES41(n, sig=sig, eps=G2_EPS, wtol=(0.25 if wkind == "fb" else 0.0), **CTRL_OPTS)
    elif ctrl_kind in VERSIONS: ctrl = ES41(n, sig=sig, eps=G2_EPS, wtol=(0.25 if wkind == "fb" else 0.0), **VERSIONS[ctrl_kind])
    else: ctrl = Beaver(n) if ctrl_kind == "beaver" else None
    wf = wtraj(wkind); state = dict(lat_ema=va / 0.35, slo=SLO_X * va); seeded = not G2_V2; stall_next = False
    qv, ql = collections.deque(), collections.deque()
    torch.cuda.synchronize()
    with torch.cuda.stream(S_DEC):
        sv0 = torch.cuda.Event(enable_timing=True); sv0.record(S_DEC)
    with torch.cuda.stream(S_PRE):
        sl0 = torch.cuda.Event(enable_timing=True); sl0.record(S_PRE)
    lastv, lastl = sv0, sl0
    t0 = time.perf_counter(); tw = t0; recs = []; vdur, ldur, lbytes = [], [], 0.0
    w = wf(0.0, state); rung = fixed if fixed is not None else (ctrl.setting(w) if ctrl else 0)
    while True:
        now = time.perf_counter(); tms = (now - t0) * 1e3
        if tms >= secs * 1e3:
            break
        while len(qv) < 2:
            with torch.cuda.stream(S_DEC):
                vg.replay(); e = torch.cuda.Event(enable_timing=True); e.record(S_DEC)
            qv.append(e)
        while len(ql) < 2:
            g = CH[lad[rung]]
            with torch.cuda.stream(S_PRE):
                g["g"].replay(); e = torch.cuda.Event(enable_timing=True); e.record(S_PRE)
            ql.append((e, rung))
        while qv and qv[0].query():
            e = qv.popleft(); vdur.append(lastv.elapsed_time(e)); lastv = e
        while ql and ql[0][0].query():
            e, rr = ql.popleft(); d = lastl.elapsed_time(e); lastl = e
            if rr == rung or G2_V2: ldur.append(d); lbytes += CH[lad[rr]]["bytes"]
        if (now - tw) * 1e3 >= WIN_MS:
            stall = G2_V2 and ((now - tw) * 1e3 > 3 * WIN_MS or stall_next); stall_next = G2_V2 and (now - tw) * 1e3 > 3 * WIN_MS
            tv = (va / statistics.mean(vdur)) if vdur else None
            tl = (lbytes / sum(ldur) / r0) if ldur else None
            if vdur and not stall:
                if not seeded: state["lat_ema"] = statistics.mean(vdur); seeded = True
                else: state["lat_ema"] = 0.7 * state["lat_ema"] + 0.3 * statistics.mean(vdur)
            recs.append([round(tms, 2), rung, w[0], w[1], tv, tl, len(vdur), len(ldur), [round(x, 4) for x in vdur]] + ([1 if stall else 0] if G2_V2 else []))
            if ctrl is not None and tv is not None and tl is not None and not stall: ctrl.observe(w, tv, tl)
            w = wf(tms, state)
            if fixed is None and ctrl is not None: rung = ctrl.setting(w)
            vdur, ldur, lbytes = [], [], 0.0; tw = now
        else:
            time.sleep(0.0001)
    torch.cuda.synchronize()
    extra = dict(aborts=ctrl.aborts, resets=ctrl.resets, probes=ctrl.probes) if isinstance(ctrl, ES41) else {}
    return recs, extra

# ---------------- gate (as G1/G1b)
ga = arm("s8x4", "none", SECS_ALONE, -1, vstream=S_Dg, vkey="s8x4@ref")
ok = abs(ga["GBs_all"] / ANCHOR - 1) <= 0.15
emit(dict(kind="gate", s8x4_ref_GBs=round(ga["GBs_all"]), anchor=ANCHOR, ok=ok, smoke=SMOKE))
print(f"gate: partition s8x4 {ga['GBs_all']:.0f} GB/s (anchor {ANCHOR:.0f}, {ga['GBs_all'] / ANCHOR - 1:+.1%}) -> ok {ok}", flush=True)
if not ok and not SMOKE:
    print("STOP: gate failed (pre-registered)", flush=True); sys.exit(5)

PAIRS = [(v, f) for v in ("s8x4", "v6_128", "moe_128") for f in ("stream", "pmoe")]
WK = ["eq", "Dhi", "Phi", "sw200", "fb"]
for rep in range(G2_REPS):
    print(f"== rep {rep} {time.strftime('%T')} ({el()})", flush=True)
    order = PAIRS[:]; random.Random(rep * 31 + 5).shuffle(order)
    for v, fam in order:
        if time.time() - T_START > BUDGET: print(f"budget: skip {v}|{fam}", flush=True); continue
        try:
            sig = 0.02
            for r_, nm in enumerate(FAM[fam]):                                       # fixed rungs (contention = rung 0)
                recs, _ = g2run(v, fam, None, "eq", G2_FIX, fixed=r_)
                if r_ == 0:
                    js = [a[4] + a[5] for a in recs[2:] if a[4] is not None and a[5] is not None]
                    sig = max(0.01, statistics.pstdev(js) / math.sqrt(2)) if len(js) > 3 else 0.02
                emit(dict(kind="g2fix", rep=rep, victim=v, fam=fam, rung=r_, load=nm, recs=recs))
            cells = [(c, k) for c in (G2_ARMS or ("v41", "beaver")) for k in WK]; random.Random(rep * 7 + len(v)).shuffle(cells)
            recs, _ = g2run(v, fam, None, "eq", G2_SECS, fixed=0)                  # contention run, same length, before ...
            emit(dict(kind="g2cont", rep=rep, victim=v, fam=fam, idx=0, recs=recs))
            for c, k in cells:
                recs, extra = g2run(v, fam, c, k, G2_SECS, sig=sig)
                emit(dict(kind="g2run", rep=rep, victim=v, fam=fam, ctrl=c, wk=k, sig=sig, recs=recs, **extra))
            recs, _ = g2run(v, fam, None, "eq", G2_SECS, fixed=0)                  # ... and after the controller runs
            emit(dict(kind="g2cont", rep=rep, victim=v, fam=fam, idx=1, recs=recs))
            print(f"   {v}|{fam} done ({el()}), sigma_T {sig:.3f}", flush=True)
        except Exception as ex:
            print(f"pair {v}|{fam} FAILED {ex!r}", flush=True)
    try:
        if not G2_NO_OVH: overhead_rounds(rep)
    except Exception as ex:
        print(f"overhead rep {rep} FAILED {ex!r}", flush=True)
print(f"g2 done {el()}", flush=True)
