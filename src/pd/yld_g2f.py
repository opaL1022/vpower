"""yld_g2f.py -- BWA G2f (2026-12-05; pre-registration pd/MEASURE.md "BWA G2f"). Copied from yld_g2e.py (not modified): placements
generated from the per-node side check (first GPU run of that harness). Arms: "final" = G2d final + C2 (R3 symmetric: bwa_ctrl5.ES8
jlow=True), budget abort B0; "finalb" = the same + candidate (b): no budget abort inside a probe (abort="sprt").
Schedule: reps 0-1 = all 6 pairs x {eq, Dhi, fb} x both arms; then "focus" reps (as many as the budget allows) with only the
oracle~0 cells s8x4|stream eq, v6_128|pmoe eq, v6_128|pmoe fb and the cascade cell s8x4|pmoe eq, both arms. Every block (pair x rep)
has its own fixed arms and two contention runs, as in G2b-G2d.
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
# ====================================================================================================================================
# G2b (new)
import collections, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bwa_ctrl import ES41, Beaver, VERSIONS
yy = ctypes.CDLL(os.environ["YY_LIB"])
WIN_MS = 10.0
G2_SECS = float(os.environ.get("G2_SECS", "0.4" if SMOKE else "2.0"))
G2_FIX = float(os.environ.get("G2_FIX", "0.15" if SMOKE else "0.6"))
G2_REPS = int(os.environ.get("G2_REPS", "1" if SMOKE else "2"))
SLO_X = 2.0; G2_EPS = 0.0005; V51 = VERSIONS.get("v5.1", VERSIONS["v5+lag"])   # v5.1 == v5+lag (bwa_ctrl.py as run in 971170)
STOP = []
def stop(msg):
    print(f"STOP: {msg}", flush=True); emit(dict(kind="stop", msg=msg)); sys.exit(9)

# ---- placement tables (pd/MEASURE.md 記憶體分區 Q1 + wiki GPC page): group -> smids, side, GPC
def grp_smids(g):
    if g < 8: b = 2 * g; return {b, b + 1, b + 16, b + 17, b + 32, b + 33, b + 48, b + 49}
    if g < 15: b = 64 + 2 * (g - 8); return {b, b + 1, b + 14, b + 15, b + 28, b + 29, b + 42, b + 43}
    return set(range(120, 132))
SIDE0 = set().union(*[grp_smids(g) for g in (0, 4, 5, 6, 11, 12, 13)]) | {120, 121} | set(range(124, 132))
def gpc_of(s):
    for g in range(15):
        if s in grp_smids(g): return g if g < 8 else g - 7
    return 0 if s >= 124 else (6 if s in (120, 121) else -1)
def place(ids):
    ids = set(ids); return dict(n=len(ids), side0=len(ids & SIDE0), side1=len(ids - SIDE0),
                                gpcs=sorted({gpc_of(s) for s in ids}), per_gpc={g: sum(1 for s in ids if gpc_of(s) == g) for g in range(-1, 8)})
def gc_stream(groups, dummy):
    A_ = (ctypes.c_int * len(groups))(*groups); B_ = (ctypes.c_int * 1)(dummy); o = (ctypes.c_ulonglong * 2)(); n = (ctypes.c_int * 2)()
    rc = gclib.vp_gc_streams(A_, len(groups), B_, 1, o, n)
    if rc != 0: stop(f"green context {groups} rc {rc}")
    return ExternalStream(stream_ptr=o[0], device=dev), int(n[0]), o[0]
def gc_ids(handle):
    ids = (ctypes.c_int * 256)(); n = gclib.vp_gc_smids(ctypes.c_ulonglong(handle), ids, 256); return sorted(ids[i] for i in range(min(n, 256)))
import yld_side, yld_place
SIDE = yld_side.side_check(dev, lib=os.environ["YS_LIB"])
SIDE_USABLE = yld_place.side_valid(SIDE)
PL = yld_place.make_placements(SIDE["side"]) if SIDE_USABLE else None
if PL is not None and PL["ok"]:
    SIDE0 = {int(k) for k, v in SIDE["side"].items() if v == 0}
    if 0 not in SIDE0: SIDE0 = {int(k) for k, v in SIDE["side"].items() if v == 1}      # keep "side 0" = SM 0's side
    P64S_G, P64S_D = PL["P64s"]["groups"], PL["P64s"]["dummy"]; P64C_G, P64C_D = PL["P64c"]["groups"], PL["P64c"]["dummy"]; PLACE_SRC = "measured"
else:
    P64S_G, P64S_D, P64C_G, P64C_D, PLACE_SRC = list(range(8)), 14, [1, 2, 3, 7, 8, 9, 10, 14], 0, "table (side not verified)"
emit(dict(kind="side", place_src=PLACE_SRC, usable=SIDE_USABLE, placements=({k: PL[k] for k in ("P64s", "P64c", "ok", "why", "mixed")} if PL else None),
          **{k: (v if k != "side" else {str(a): b for a, b in v.items()}) for k, v in SIDE.items() if k != "gaps"}))
print(f"side check: table-ok {SIDE['ok']} usable {SIDE_USABLE} gap_A {SIDE['gap_A']} amb {SIDE['n_amb']} agree {SIDE['agree']}/132 -> placements from {PLACE_SRC}: "
      f"P64s {P64S_G} P64c {P64C_G}", flush=True)
GCS = {}
for nm, groups, dummy in (("P92", list(range(5, 16)), 0), ("P64s", P64S_G, P64S_D), ("P64c", P64C_G, P64C_D),
                          ("P40", list(range(5)), 14)):
    s, nsm, h = gc_stream(groups, dummy); ids = gc_ids(h)
    want = set().union(*[grp_smids(g) for g in groups])
    GCS[nm] = dict(s=s, groups=groups, nsm=nsm, ids=ids, match=(set(ids) == want), place=place(ids))
    print(f"green context {nm}: groups {groups} -> {nsm} SM, measured {len(ids)}, table match {set(ids) == want}, place {place(ids)}", flush=True)
REFP = dict(victim_P40=place(pinfo["ref_dec"]))
emit(dict(kind="g2bgc", gcs={k: {a: b for a, b in v.items() if a != "s"} for k, v in GCS.items()}, ref=REFP))
if not all(v["match"] for v in GCS.values()): stop("green-context SM sets do not match the side / GPC table (placement not controlled)")
# graph replay keeps the green-context SM set?
o = torch.full((4 * 132,), -1, dtype=torch.int32, device=dev)
with torch.cuda.stream(GCS["P64c"]["s"]):
    gtest = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gtest, stream=GCS["P64c"]["s"]):
        yk.yk_smids(sp(GCS["P64c"]["s"]), 4 * 132, vp(o))
    o.fill_(-1); gtest.replay()
torch.cuda.synchronize(); gids = set(o.cpu().tolist()) - {-1}
emit(dict(kind="g2bgraphplace", ids=sorted(gids), ok=gids <= set(GCS["P64c"]["ids"])))
print(f"graph replay on P64c: {len(gids)} SMs, subset of the context: {gids <= set(GCS['P64c']['ids'])}", flush=True)
if not gids <= set(GCS["P64c"]["ids"]): stop("graph replayed on a green-context stream ran outside its SM set")
# concurrency: green context stream and S_DEC run at the same time?
torch.cuda.synchronize(); t0c = time.perf_counter()
yy.yy_sleep(sp(S_DEC), 132, U64 := ctypes.c_ulonglong(2_000_000)); yy.yy_sleep(sp(GCS["P64s"]["s"]), 64, ctypes.c_ulonglong(2_000_000))
torch.cuda.synchronize(); conc_ms = (time.perf_counter() - t0c) * 1e3
emit(dict(kind="g2bconc", ms=conc_ms)); print(f"concurrency check: two 2-ms sleeps took {conc_ms:.2f} ms", flush=True)
if conc_ms > 3.2: stop(f"green-context stream and S_DEC did not overlap ({conc_ms:.2f} ms for two 2-ms kernels)")

# ---- Y (bounded yield) buffers and correctness gate
ITEM = yy.yy_item(); NREPY = yy.yy_nrep()
YB = 1 << 30; ybuf = torch.randint(0, 256, (YB,), dtype=torch.uint8, device=dev, generator=gen); NIT = YB // ITEM
yflag = torch.zeros(NREPY * 32, dtype=torch.int32, device=dev)
ygidx = torch.zeros(1, dtype=torch.int64, device=dev); ylctr = torch.zeros(8, dtype=torch.int32, device=dev)
ydone = torch.zeros(1, dtype=torch.int64, device=dev); ycsum = torch.zeros(1, dtype=torch.int64, device=dev)
ycov = torch.zeros(NIT, dtype=torch.int32, device=dev)
NOCOV = ctypes.c_void_p(0); BIG = 0xFFFFFFFF; INF64 = ctypes.c_ulonglong(2 ** 62)
ref = 0
for c in range(0, YB, 1 << 26):
    ref += int((ybuf[c:c + (1 << 26)].view(torch.int32).to(torch.int64) & 0xFFFFFFFF).sum().item())
ref &= (1 << 64) - 1
def ycall(s, quota=BIG, limit=None, cov=False):
    return yy.yy_rl(sp(s), NBP, vp(ybuf), ctypes.c_size_t(YB), vp(yflag), vp(ygidx), vp(ylctr), 0, ctypes.c_uint(quota),
                    ctypes.c_ulonglong(limit) if limit is not None else INF64, vp(ydone), vp(ycsum), vp(ycov) if cov else NOCOV)
def yflag_set(s, v): yy.yy_flag(sp(s), vp(yflag), ctypes.c_uint(v))
def ygate(mode, seed):
    for t in (ygidx, ydone, ycsum, ycov): t.zero_()
    yflag.zero_(); torch.cuda.synchronize(); rng = random.Random(seed); launches = 0; yields = 0
    while int(ygidx.item()) < NIT and launches < 4000:
        if mode == "none": ycall(S_PRE, limit=NIT, cov=True)
        elif mode == "forced":                                    # every launch is interrupted mid-kernel by the flag from S_DEC
            ycall(S_PRE, limit=NIT, cov=True)
            with torch.cuda.stream(S_DEC): torch.cuda._sleep(int(rng.uniform(5, 40) * 1980))
            yflag_set(S_DEC, 1); yields += 1
        else:                                                     # random: random quota, random pre-set or mid-kernel flag
            r = rng.random()
            if r < 0.3: yflag_set(S_PRE, 1); yields += 1
            ycall(S_PRE, quota=rng.choice([1, 7, 100, 1000, BIG]), limit=NIT, cov=True)
            if 0.3 <= r < 0.6:
                with torch.cuda.stream(S_DEC): torch.cuda._sleep(int(rng.uniform(5, 60) * 1980))
                yflag_set(S_DEC, 1); yields += 1
        torch.cuda.synchronize(); yflag_set(S_PRE, 0); torch.cuda.synchronize(); launches += 1
    cov = ycov.cpu(); ok = bool((cov == 1).all()) and int(ydone.item()) == NIT * ITEM and (int(ycsum.item()) & ((1 << 64) - 1)) == ref
    res = dict(kind="ygate", mode=mode, launches=launches, yields=yields, ok=ok, cov_min=int(cov.min()), cov_max=int(cov.max()),
               done=int(ydone.item()), want=NIT * ITEM, csum_ok=(int(ycsum.item()) & ((1 << 64) - 1)) == ref)
    emit(res); print(f"Y gate {mode}: {res}", flush=True); return ok
if not all([ygate("none", 1), ygate("forced", 2), ygate("random", 3)]): stop("Y correctness gate failed (pre-registered)")
for t in (ygidx, ydone, ycsum): t.zero_()
torch.cuda.synchronize()

# ---- chunk graphs (~1 ms alone)
def mk_chunk(nm, fn, s, nbytes):
    tc = tcall(fn, s); k = max(1, round(1.0 / tc))
    with torch.cuda.stream(s):
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            for _ in range(k): fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(6):
        with torch.cuda.stream(s):
            e0 = torch.cuda.Event(enable_timing=True); e0.record(s); g.replay(); e1 = torch.cuda.Event(enable_timing=True); e1.record(s)
        torch.cuda.synchronize(); ts.append(e0.elapsed_time(e1))
    am = statistics.median(ts[1:]); CH[nm] = dict(g=g, k=k, s=s, bytes=(nbytes * k if nbytes else None), alone_ms=am)
    if nbytes: print(f"chunk {nm}: {k} calls, alone {am:.3f} ms, {nbytes * k / am / 1e6:.0f} GB/s (model bytes)", flush=True)
    else: print(f"chunk {nm}: {k} calls, alone {am:.3f} ms (dynamic bytes)", flush=True)
CH = {}
CAPN = [f"c{int(c):04d}" for c in CAPS]
for nm in ["inf"] + CAPN: mk_chunk(nm, L[nm], S_PRE, LB[nm])
mk_chunk("Y", lambda: ycall(S_PRE, quota=NIT), S_PRE, None)
for nm in ("pmoe", "pm85", "pm70", "pm55", "pm40"): mk_chunk(nm, L[nm], S_PRE, LB[nm])
for nm, gc in (("pm@92", "P92"), ("pm@64s", "P64s"), ("pm@64c", "P64c"), ("pm@40", "P40")):
    mk_chunk(nm, pmoe_call, GCS[gc]["s"], W_BYTES)
mk_chunk("inf@P92", rl(GCS["P92"]["s"], NBP, psbuf, PSB, 0.0), GCS["P92"]["s"], PSB)
# Y chunk alone rate (flag 0): bytes from the device counter
torch.cuda.synchronize(); d0 = int(ydone.item())
with torch.cuda.stream(S_PRE):
    e0 = torch.cuda.Event(enable_timing=True); e0.record(S_PRE)
    for _ in range(4): CH["Y"]["g"].replay()
    e1 = torch.cuda.Event(enable_timing=True); e1.record(S_PRE)
torch.cuda.synchronize(); yrate = (int(ydone.item()) - d0) / e0.elapsed_time(e1) / 1e6
irate = CH["inf"]["bytes"] / CH["inf"]["alone_ms"] / 1e6
print(f"Y alone {yrate:.0f} GB/s vs inf {irate:.0f} ({yrate / irate:.3f})", flush=True)
emit(dict(kind="g2bY", y_GBs=yrate, inf_GBs=irate))
if yrate < 0.85 * irate: stop(f"Y alone rate {yrate:.0f} < 0.85 x inf {irate:.0f}")
FAMO = {"stream": ["inf"] + CAPN, "pmoe": ["pmoe", "pm85", "pm70", "pm55", "pm40"]}
FAML = {"stream": FAMO["stream"] + ["Y"], "pmoe": FAMO["pmoe"] + ["pm@92", "pm@64s", "pm@40"]}
FIXONLY = {"stream": [], "pmoe": ["pm@64c"]}
PARTP = {"stream": "inf@P92", "pmoe": "pm@92"}
RATE0 = {fam: CH[l[0]]["bytes"] / CH[l[0]]["alone_ms"] for fam, l in FAMO.items()}
# victims: whole card (as G2) and on the reference partition (same k calls per graph), alone chunk times with the flag brackets
def vgraph_k(nm, s, key, k):
    with torch.cuda.stream(s):
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            for _ in range(k): VF[nm](s)
        torch.cuda.synchronize(); g.replay(); torch.cuda.synchronize()
    VG[key] = g; VK[key] = k
for v in ("s8x4", "v6_128", "moe_128"): vgraph_k(v, S_Dg, v + "@P40", VK[v])
def vrep(key, s):
    yflag_set(s, 1); VG[key].replay(); yflag_set(s, 0)
VAL = {}
for v in ("s8x4", "v6_128", "moe_128"):
    for key, s in ((v, S_DEC), (v + "@P40", S_Dg)):
        ts = []
        for _ in range(8):
            with torch.cuda.stream(s):
                e0 = torch.cuda.Event(enable_timing=True); e0.record(s); vrep(key, s); e1 = torch.cuda.Event(enable_timing=True); e1.record(s)
            torch.cuda.synchronize(); ts.append(e0.elapsed_time(e1))
        VAL[key] = statistics.median(ts[2:])
    print(f"victim {v}: chunk alone {VAL[v]:.3f} ms whole card, {VAL[v + '@P40']:.3f} ms on P40", flush=True)
emit(dict(kind="g2cal", chunks={k: dict(k=c["k"], bytes=c["bytes"], alone_ms=c["alone_ms"]) for k, c in CH.items()}, victims=VAL,
          rate0=RATE0, win_ms=WIN_MS, secs=G2_SECS, fix=G2_FIX, slo_x=SLO_X, famo=FAMO, faml=FAML, fixonly=FIXONLY, partp=PARTP))

def wtraj(kind):
    if kind == "eq": return lambda t, st_: (1.0, 1.0)
    if kind == "Dhi": return lambda t, st_: (1.0, 0.2)
    if kind == "sw200": return lambda t, st_: ((1.0, 0.2) if int(t // 200.0) % 2 == 0 else (0.2, 1.0))
    if kind == "fb": return lambda t, st_: (st_["lat_ema"] / st_["slo"], 1.0)
    raise ValueError(kind)
# ====================================================================================================================================
# G2c (new)
from bwa_ctrl2 import ES5
from bwa_ctrl5 import ES8
from bwa_ctrl import Beaver
class NoReset:
    def _changed(self, w): return self.lastw is None
class ES5n(NoReset, ES5): pass
class ES8n(NoReset, ES8): pass
VFIN = dict(V51); VFIN.update(jump=1.2, seq=True, hk=6.0)
# (side check moved before the green contexts; see the top of the G2b section)
PSTREAM = GCS["P92"]["s"]
def chunk_for(fam, nm): return PARTP[fam] if nm == "part" else nm
ypin = torch.zeros(64, dtype=torch.int64, pin_memory=True); YP = [0]
class Toggle:
    def __init__(self, a, b): self.a, self.b, self.k = a, b, 0
    def setting(self, w): return self.a if self.k % 2 == 0 else self.b
    def observe(self, w, mv, ml): self.k += 1
def g2run(v, fam, ladder, ctrl_kind, wkind, secs, sig=0.02, fixed=None, origin=0, check=False, warm=None):
    """ladder = list of setting names (chunk names or 'part'); fixed = setting name. recs [t_ms, setting, w_v, w_l, T_v, T_l, n_v,
    n_l, victim chunk ms list, stall]. T_v = whole-card alone chunk / chunk time for every setting (same yardstick)."""
    va = VAL[v]; r0 = RATE0[fam]; n = len(ladder) if ladder else 0
    ctrl = None
    kw = dict(sig=sig, eps=G2_EPS, wtol=(0.25 if wkind == "fb" else 0.0), **V51)
    if ctrl_kind == "v51": ctrl = ES41(n, **kw)
    elif ctrl_kind == "b": ctrl = ES5(n, origin=origin, far=False, **kw)
    elif ctrl_kind == "toggle": ctrl = Toggle(0, ladder.index("part"))
    elif ctrl_kind == "final": ctrl = ES8n(n, origin=origin, sig=sig, eps=G2_EPS, wtol=0.0, jlow=True, abort="B0", **VFIN)
    elif ctrl_kind == "finalb": ctrl = ES8n(n, origin=origin, sig=sig, eps=G2_EPS, wtol=0.0, jlow=True, abort="sprt", **VFIN)
    elif ctrl_kind == "beaver": ctrl = Beaver(n)
    state = dict(lat_ema=va / 0.35, slo=SLO_X * va, latw=(warm if warm else va / 0.35)); seeded = False; stall_next = False
    wf = (lambda t, st_: (st_["latw"] / st_["slo"], 1.0)) if wkind == "fbA" else wtraj(wkind)
    c0n = FAML[fam][0]; prevset = None; a_viol = 0
    qv, ql = collections.deque(), collections.deque()
    torch.cuda.synchronize(); ylast = int(ydone.item())
    with torch.cuda.stream(S_DEC):
        lastv = torch.cuda.Event(enable_timing=True); lastv.record(S_DEC)
    with torch.cuda.stream(S_PRE):
        lastl = torch.cuda.Event(enable_timing=True); lastl.record(S_PRE)
    lvs, lvev = S_DEC, lastv; lls, llev = S_PRE, lastl
    VSE, LSE = [], []                                                  # (start, end) events for the overlap check
    t0 = time.perf_counter(); tw = t0; recs = []; vdur, ldur, lbytes = [], [], 0.0
    w = wf(0.0, state)
    cur = fixed if fixed is not None else ladder[ctrl.setting(w) if ctrl else 0]
    while True:
        now = time.perf_counter(); tms = (now - t0) * 1e3
        if tms >= secs * 1e3: break
        while len(qv) < 2:
            vkey, vs = ((v + "@P40", S_Dg) if cur == "part" else (v, S_DEC))
            if vs is not lvs: vs.wait_event(lvev)
            with torch.cuda.stream(vs):
                es = torch.cuda.Event(enable_timing=True) if check else None
                if check: es.record(vs)
                vrep(vkey, vs); e = torch.cuda.Event(enable_timing=True); e.record(vs)
            if check: VSE.append((es, e))
            qv.append(e); lvs, lvev = vs, e
        while len(ql) < 2:
            cn = chunk_for(fam, cur); c = CH[cn]; s = c["s"]
            if s is not lls: s.wait_event(llev)
            with torch.cuda.stream(s):
                es = torch.cuda.Event(enable_timing=True) if check else None
                if check: es.record(s)
                c["g"].replay(); slot = None
                if c["bytes"] is None:
                    slot = YP[0] % 64; YP[0] += 1; ypin[slot:slot + 1].copy_(ydone, non_blocking=True)
                e = torch.cuda.Event(enable_timing=True); e.record(s)
            if check: LSE.append((es, e))
            ql.append((e, cn, slot)); lls, llev = s, e
        while qv and qv[0].query():
            e = qv.popleft(); vdur.append(lastv.elapsed_time(e)); lastv = e
        while ql and ql[0][0].query():
            e, nm, slot = ql.popleft(); d = lastl.elapsed_time(e); lastl = e; ldur.append(d)
            if slot is None: lbytes += CH[nm]["bytes"]
            else: yv = int(ypin[slot]); lbytes += yv - ylast; ylast = yv
        if (now - tw) * 1e3 >= WIN_MS:
            stall = (now - tw) * 1e3 > 3 * WIN_MS or stall_next; stall_next = (now - tw) * 1e3 > 3 * WIN_MS
            tv = (va / statistics.mean(vdur)) if vdur else None
            tl = (lbytes / sum(ldur) / r0) if ldur else None
            if vdur and not stall:
                if not seeded: state["lat_ema"] = statistics.mean(vdur); seeded = True
                else: state["lat_ema"] = 0.7 * state["lat_ema"] + 0.3 * statistics.mean(vdur)
            clean = vdur and not stall and cur == c0n and prevset == c0n
            if clean: state["latw"] = 0.7 * state["latw"] + 0.3 * statistics.mean(vdur)
            prevset = cur
            recs.append([round(tms, 2), cur, w[0], w[1], tv, tl, len(vdur), len(ldur), [round(x, 4) for x in vdur], 1 if stall else 0])
            if ctrl is not None and tv is not None and tl is not None and not stall: ctrl.observe(w, tv, tl)
            wnew = wf(tms, state)
            if wkind == "fbA" and wnew != w and not clean: a_viol += 1
            w = wnew
            if fixed is None and ctrl is not None: cur = ladder[ctrl.setting(w)]
            vdur, ldur, lbytes = [], [], 0.0; tw = now
        else:
            time.sleep(0.0001)
    torch.cuda.synchronize()
    extra = dict(aborts=ctrl.aborts, resets=ctrl.resets, probes=ctrl.probes) if isinstance(ctrl, (ES41, ES5, ES8)) else {}
    if wkind == "fbA": extra["a_viol"] = a_viol
    if check:
        ov = lambda L: min((L[i - 1][1].elapsed_time(L[i][0]) for i in range(1, len(L))), default=0.0)
        extra.update(min_gap_v_ms=ov(VSE), min_gap_l_ms=ov(LSE), n_v=len(VSE), n_l=len(LSE),
                     switches=sum(1 for i in range(1, len(recs)) if recs[i][1] != recs[i - 1][1]))
    return recs, extra

# ---- gate (as G1/G1b/G2)
ga = arm("s8x4", "none", SECS_ALONE, -1, vstream=S_Dg, vkey="s8x4@ref")
ok = abs(ga["GBs_all"] / ANCHOR - 1) <= 0.15
emit(dict(kind="gate", s8x4_ref_GBs=round(ga["GBs_all"]), anchor=ANCHOR, ok=ok, smoke=SMOKE))
print(f"gate: partition s8x4 {ga['GBs_all']:.0f} GB/s (anchor {ANCHOR:.0f}, {ga['GBs_all'] / ANCHOR - 1:+.1%}) -> ok {ok}", flush=True)
if not ok and not SMOKE: stop("gate failed (pre-registered)")
# ---- stream-switch check (pre-registered stop): toggle contention <-> part every window
for v_, fam_ in (("s8x4", "stream"), ("moe_128", "pmoe")):
    recs, ex = g2run(v_, fam_, [FAML[fam_][0], "part"], "toggle", "eq", 0.3, check=True)
    emit(dict(kind="switchcheck", victim=v_, fam=fam_, **ex))
    print(f"switch check {v_}|{fam_}: {ex}", flush=True)
    if ex["switches"] < 5 or ex["min_gap_v_ms"] < -0.005 or ex["min_gap_l_ms"] < -0.005:
        stop(f"stream switch check failed {v_}|{fam_}: {ex}")

def ladder_b(fam):
    low = (["pm@92", "pm@64s", "pm@40", "part"] if fam == "pmoe" else ["part"])
    high = [x for x in FAML[fam][1:] if x not in low]
    return list(reversed(low)) + [FAML[fam][0]] + high, len(low)
def ladder_end(fam):          # (2c): pm@40 moved from the SM axis to after the bandwidth-axis end; stream = (b)
    if fam != "pmoe": return ladder_b(fam)
    low = ["pm@92", "pm@64s", "part"]; high = [x for x in FAML[fam][1:] if x not in low + ["pm@40"]] + ["pm@40"]
    return list(reversed(low)) + [FAML[fam][0]] + high, len(low)
PAIRS = [(v, f) for v in ("s8x4", "v6_128", "moe_128") for f in ("stream", "pmoe")]
WK = ["eq", "Dhi", "fb"]
def mean_tv(recs): g = [a[4] for a in recs[2:] if a[4] is not None and not a[9]]; return statistics.mean(g) if g else 1.0
emit(dict(kind="g2ccfg", ladder_b={f: ladder_b(f) for f in ("stream", "pmoe")}, ladder_end={f: ladder_end(f) for f in ("stream", "pmoe")}, wk=WK, vfin=VFIN))
FOCUS = {("s8x4", "stream"): ["eq"], ("v6_128", "pmoe"): ["eq", "fb"], ("s8x4", "pmoe"): ["eq"]}
NREP_MAX = int(os.environ.get("G2_NREP_MAX", "3" if SMOKE else "12")); NFULL = 1 if SMOKE else 2
def block(rep, v, fam, wks):
    sig = 0.02; tvs = {}
    for nm in FAML[fam] + FIXONLY[fam] + ["part"]:
        recs, _ = g2run(v, fam, None, None, "eq", G2_FIX, fixed=nm)
        tvs[nm] = mean_tv(recs)
        if nm == FAML[fam][0]:
            js = [a[4] + a[5] for a in recs[2:] if a[4] is not None and a[5] is not None]
            sig = max(0.01, statistics.pstdev(js) / math.sqrt(2)) if len(js) > 3 else 0.02
        emit(dict(kind="g2fix", rep=rep, victim=v, fam=fam, load=nm, recs=recs))
    longlad = [FAML[fam][0]] + sorted(FAML[fam][1:], key=lambda x: tvs[x])
    le, oe = ladder_end(fam)
    emit(dict(kind="g2lad", rep=rep, victim=v, fam=fam, long=longlad, end=le, end_origin=oe, tv=tvs))
    cells = [(c, k) for c in ("final", "finalb") for k in wks]; random.Random(rep * 7 + len(v) + len(fam)).shuffle(cells)
    recs, _ = g2run(v, fam, None, None, "eq", G2_SECS, fixed=FAML[fam][0])
    emit(dict(kind="g2cont", rep=rep, victim=v, fam=fam, idx=0, recs=recs))
    gv = [x for a_ in recs[2:] if not a_[9] for x in a_[8]]; warm = statistics.mean(gv) if gv else None
    for c, k in cells:
        recs, extra = g2run(v, fam, le, c, ("fbA" if k == "fb" else k), G2_SECS, sig=sig, origin=oe, warm=warm)
        emit(dict(kind="g2run", rep=rep, victim=v, fam=fam, ctrl=c, wk=k, sig=sig, ladder=le, recs=recs, warm=warm, **extra))
        if extra.get("a_viol", 0) > 0: stop(f"(A) weight changed outside a clean contention window: {v}|{fam} {c} {extra}")
        if c == "finalb" and extra.get("aborts", 0) > 0: stop(f"finalb aborted inside a probe (abort='sprt' must never abort): {v}|{fam} {k} {extra}")
    recs, _ = g2run(v, fam, None, None, "eq", G2_SECS, fixed=FAML[fam][0])
    emit(dict(kind="g2cont", rep=rep, victim=v, fam=fam, idx=1, recs=recs))
    print(f"   rep {rep} {v}|{fam} {wks} done ({el()}), sigma_T {sig:.3f}", flush=True)
emit(dict(kind="g2fcfg", focus={f"{a}|{b}": w for (a, b), w in FOCUS.items()}, nrep_max=NREP_MAX))
for rep in range(NREP_MAX):
    full = rep < NFULL
    print(f"== rep {rep} ({'full' if full else 'focus'}) {time.strftime('%T')} ({el()})", flush=True)
    order = (PAIRS[:] if full else list(FOCUS)); random.Random(rep * 31 + 17).shuffle(order)
    for v, fam in order:
        if time.time() - T_START > BUDGET: print(f"budget: skip rep {rep} {v}|{fam}", flush=True); continue
        try: block(rep, v, fam, WK if full else FOCUS[(v, fam)])
        except SystemExit: raise
        except Exception as ex: print(f"block rep {rep} {v}|{fam} FAILED {ex!r}", flush=True)
print(f"g2f done {el()}", flush=True)
