"""yld_bwa.py -- BWA G1: response curves in the WHOLE-CARD shared configuration (= baseline pd_prio_go: no SM partition, decode
kernels on a high-priority stream, prefill kernels on a low-priority stream, both may use all 132 SMs), 2026-12-04.
Pre-registration: pd/MEASURE.md "BWA G1：整卡共用組態下的響應曲線、token bucket 開銷與重疊旗標".
Harness mechanics (%globaltimer probes, 40/60 ms ON/OFF load bursts, graph-timed victims, cap calibration, nvidia-smi sampler)
are copied from yld_pm.py / yld_rl.py (jobs 962527 / 962035); those files are not modified. Kernels: yld_bwa_k.cu.
  streams  : S_DEC = torch.cuda.Stream(priority=-1) (high), S_PRE = priority 0 (as yld_bench.py / yld_slice.py). Fixed grids:
             decode-type stream kernels 320 blocks (= 40 SM x 8, as s8x4 in the partition harness), prefill-type 736 blocks
             (= 92 x 8); 320 + 736 = 1056 = 132 x 8 resident slots, so the stream kernels never queue for SM slots by grid size.
  (a) victims on S_DEC {spin, clk, s8x4, v6_128, moe_128} x prefill-side loads on S_PRE {inf, c3000, c2400, c1800, c1100, c0500
      (yk_rl, 736 blocks, caps calibrated alone once), pmoe (Triton fused_moe fp8 M=2048, own 604 MB weights)}; plus GATED loads
      g1800 / g0500 (yk_rlf: limited only while the victim's flag is set; the victim stream writes flag=1 right before and flag=0
      right after each victim graph) with victims {s8x4, clk}.
  (b) reverse: prefill-type victims on S_PRE {pmoe, pstr (= yk_rl inf, 736 blocks), clk} x decode-type loads on S_DEC
      {dinf, d1800, d1100, d0800, d0500} (yk_rl, 320 blocks, caps calibrated alone on S_DEC).
  (c) overhead at cap = inf, alone on S_PRE, ROUNDS interleaved rounds per rep (random order inside a round):
      plain (yk_rl, no pacing code), c99k (yk_rl cap 99,000), f0 (yk_rlf flag 0), f1 (yk_rlf flag 1, cap 99,000).
  (d) flag reaction: yk_rlf (cap c1800 and c0500 nominal) runs back to back on S_PRE while S_DEC issues NEV set/clear pairs
      (yk_flag, ~150 us apart); every 64th warp records when it first sees each flag change; latency = observe - write.
  partition reference (same job): green contexts decode = groups 0-4, prefill = 5..15: s8x4 alone, | inf, | c1800 (same kernels).
gates: partition s8x4 alone within 15% of YR_ANCHOR_GBS (4044) else exit 5 (recorded only when BW_SMOKE=1).
usage: python yld_bwa.py --out DIR (env: YK_LIB, VP_GC_LIB, VP_V6_LIB, BW_SMOKE, BW_SECS, BW_SECS_ALONE, BW_REPS, BW_BUDGET_S,
                                    BW_CAPS, BW_DCAPS, BW_ROUNDS, BW_NEV, YR_ANCHOR_GBS, X2_MODEL, VP_X4_TOPK)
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
CAPS = [float(x) for x in os.environ.get("BW_CAPS", "3000,2400,1800,1100,500").split(",")]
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
ctrl = torch.zeros(4, dtype=torch.int32, device=dev)                       # [flag, seq, q bits, -]
obs = torch.zeros(MAXE * NS, dtype=torch.int64, device=dev); wlog = torch.zeros(MAXE, dtype=torch.int64, device=dev)
SEQ = [0]
def probe(s, buf, i): yk.yk_probe(sp(s), vp(buf), i)
def set_q(q_ns, s):
    with torch.cuda.stream(s): ctrl[2] = int(torch.tensor([q_ns], dtype=torch.float32).view(torch.int32).item())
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
for nm in ("pmoe", "pstr"): vgraph(nm, S_PRE, nm)
vgraph("s8x4", S_Dg, "s8x4@ref")
CLK_IT = 200000

# ---------------- loads (graphs ~8 ms)
L, LS, LB, LMETA, GRAPH, GMS, PCALL = {}, {}, {}, {}, {}, {}, {}
def add_load(name, fn, s, nbytes, meta):
    L[name] = fn; LS[name] = s; LB[name] = nbytes; LMETA[name] = meta
def calib(s, nb, buf, nbytes, c):
    a1 = nbytes / (tcall(rl(s, nb, buf, nbytes, c), s) * 1e-3) / 1e9; nom = c * c / a1
    a2 = nbytes / (tcall(rl(s, nb, buf, nbytes, nom), s) * 1e-3) / 1e9
    return nom, round(a1), round(a2)
add_load("inf", rl(S_PRE, NBP, psbuf, PSB, 0.0), S_PRE, PSB, dict(side="pre", nominal=0.0))
NOM = {}
for c in CAPS:
    nom, a1, a2 = calib(S_PRE, NBP, psbuf, PSB, c); NOM[c] = nom
    add_load(f"c{int(c):04d}", rl(S_PRE, NBP, psbuf, PSB, nom), S_PRE, PSB, dict(side="pre", target=c, first=a1, nominal=round(nom, 1), achieved=a2))
    print(f"cap c{int(c):04d}: target {c:.0f}, first {a1} -> nominal {nom:.0f} -> {a2} GB/s alone", flush=True)
add_load("pmoe", pmoe_call, S_PRE, W_BYTES, dict(side="pre"))
for c in (1800.0, 500.0):
    nom = NOM.get(c) or calib(S_PRE, NBP, psbuf, PSB, c)[0]
    add_load(f"g{int(c):04d}", rlf(S_PRE), S_PRE, PSB, dict(side="pre", gated=True, target=c, nominal=round(nom, 1), q_ns=yk.yk_rl_q_ns(NBP, ctypes.c_float(nom))))
add_load("dinf", rl(S_DEC, NBD, dsbuf, DSB, 0.0), S_DEC, DSB, dict(side="dec", nominal=0.0))
for c in DCAPS:
    nom, a1, a2 = calib(S_DEC, NBD, dsbuf, DSB, c)
    add_load(f"d{int(c):04d}", rl(S_DEC, NBD, dsbuf, DSB, nom), S_DEC, DSB, dict(side="dec", target=c, first=a1, nominal=round(nom, 1), achieved=a2))
    print(f"dcap d{int(c):04d}: target {c:.0f}, first {a1} -> nominal {nom:.0f} -> {a2} GB/s alone", flush=True)
add_load("rinf", rl(S_Pg, NBP, psbuf, PSB, 0.0), S_Pg, PSB, dict(side="ref", nominal=0.0))
add_load("rc1800", rl(S_Pg, NBP, psbuf, PSB, NOM.get(1800.0, 1800.0)), S_Pg, PSB, dict(side="ref", target=1800.0, nominal=round(NOM.get(1800.0, 1800.0), 1)))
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
    if lname != "none" and LMETA[lname].get("gated"): set_q(LMETA[lname]["q_ns"], LS[lname])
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
                if gated: flag(vstream, 1)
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
    fns = {"plain": rl(S_PRE, NBP, psbuf, PSB, 0.0), "c99k": rl(S_PRE, NBP, psbuf, PSB, 99000.0), "f0": rlf(S_PRE), "f1": rlf(S_PRE)}
    q99 = yk.yk_rl_q_ns(NBP, ctypes.c_float(99000.0))
    G = {}
    for nm, fn in fns.items():
        set_q(q99, S_PRE)
        with torch.cuda.stream(S_PRE): ctrl[0] = 1 if nm == "f1" else 0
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
                ctrl[0] = 1 if nm == "f1" else 0
                g.replay()
                e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
                e0.record(S_PRE); g.replay(); e1.record(S_PRE)
            torch.cuda.synchronize(); res[nm].append(e0.elapsed_time(e1) / k * 1e3)
    with torch.cuda.stream(S_PRE): ctrl[0] = 0
    torch.cuda.synchronize()
    emit(dict(kind="overhead", rep=rep, rounds=ROUNDS, us_per_call=res, q99_ns=q99))

def latency_arm(cap, rep):
    """(d): yk_rlf at nominal cap runs back to back on S_PRE; S_DEC issues NEV set/clear pairs ~150 us apart."""
    nom = NOM.get(cap) or calib(S_PRE, NBP, psbuf, PSB, cap)[0]; q = yk.yk_rl_q_ns(NBP, ctypes.c_float(nom))
    set_q(q, S_PRE)
    with torch.cuda.stream(S_PRE): ctrl[0] = 0
    obs.zero_(); wlog.zero_(); torch.cuda.synchronize()
    SEQ[0] = 0
    g = GRAPH["g1800"]                                                          # yk_rlf graph (reads q from ctrl at run time)
    nrep = max(2, int((NEV * 2 * 0.17 + 10) / GMS["g1800"]) + 2)
    with torch.cuda.stream(S_PRE):
        pe0 = torch.cuda.Event(enable_timing=True); pe0.record(S_PRE)
        for _ in range(nrep): g.replay()
        pe1 = torch.cuda.Event(enable_timing=True); pe1.record(S_PRE)
    with torch.cuda.stream(S_DEC):
        torch.cuda._sleep(2_000_000)                                            # let the pressurer get going
        for _ in range(min(NEV, MAXE // 2 - 1)):
            flag(S_DEC, 1); torch.cuda._sleep(300_000); flag(S_DEC, 0); torch.cuda._sleep(300_000)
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
    with torch.cuda.stream(S_PRE): ctrl[0] = 0
    torch.cuda.synchronize()
    return r

# ---------------- gate: partition reference s8x4 alone vs anchor
ga = arm("s8x4", "none", SECS_ALONE, -1, vstream=S_Dg, vkey="s8x4@ref")
ok = abs(ga["GBs_all"] / ANCHOR - 1) <= 0.15
emit(dict(kind="gate", s8x4_ref_GBs=round(ga["GBs_all"]), anchor=ANCHOR, ok=ok, smoke=SMOKE))
print(f"gate: partition s8x4 {ga['GBs_all']:.0f} GB/s (anchor {ANCHOR:.0f}, {ga['GBs_all'] / ANCHOR - 1:+.1%}) -> ok {ok}", flush=True)
if not ok and not SMOKE:
    print("STOP: gate failed (pre-registered) -> no load arms", flush=True); sys.exit(5)

VA = [v for v in ("spin", "clk", "s8x4", "v6_128", "moe_128") if v == "clk" or v in VG]
LA = ["inf"] + [f"c{int(c):04d}" for c in CAPS] + ["pmoe"]
LG = ["g1800", "g0500"]
LDEC = ["dinf"] + [f"d{int(c):04d}" for c in DCAPS]
SKIP = []
for rep in range(REPS):
    print(f"== rep {rep} {time.strftime('%T')} ({el()})", flush=True)
    cells = [("A", v, "none") for v in VA] + [("A", v, l) for v in VA for l in LA] + [("A", v, l) for v in ("s8x4", "clk") for l in LG]
    cells += [("A", "none", l) for l in LA + LG]
    cells += [("B", v, "none") for v in ("pmoe", "pstr", "clk")] + [("B", v, l) for v in ("pmoe", "pstr", "clk") for l in LDEC]
    cells += [("A", "none", l) for l in LDEC]
    cells += [("R", "s8x4", "none"), ("R", "s8x4", "rinf"), ("R", "s8x4", "rc1800"), ("R", "none", "rinf"), ("R", "none", "rc1800")]
    random.Random(rep * 131 + 17).shuffle(cells)
    for grp, v, l in cells:
        if time.time() - T_START > BUDGET: SKIP.append((grp, v, l)); continue
        try:
            secs = SECS_ALONE if l == "none" or v == "none" else SECS
            if grp == "A": emit(arm(v, l, secs, rep))
            elif grp == "B": emit(arm(v, l, secs, rep, vstream=S_PRE, vkey=(v if v != "clk" else "clk")))
            else: emit(arm(v, l, secs, rep, vstream=S_Dg, vkey="s8x4@ref"))
        except Exception as ex:
            print(f"arm {grp} {v}|{l} FAILED {ex!r}", flush=True)
    try:
        overhead_rounds(rep)
        for c in (1800.0, 500.0): emit(latency_arm(c, rep))
    except Exception as ex:
        print(f"overhead/latency rep {rep} FAILED {ex!r}", flush=True)
print(f"ybw done {el()}, skipped {len(SKIP)} arms (budget {BUDGET:.0f} s)", flush=True)
