"""yld_pm.py -- "limit traffic" gap, part 2: a REAL fused_moe pressurer (pmoe, M=2048) whose traffic is limited indirectly by
giving it fewer SMs (green context of 92 / 64 / 48 / 32 / 16 SMs), next to decode-type victims on 8-SM groups 0-4 (2026-12-04).
Pre-registration: pd/MEASURE.md "只切流量（續）：真實 fused_moe 施壓者用 SM 數間接限流".
Harness mechanics (green contexts, %globaltimer probes, 40/60 ms ON/OFF bursts, graph-timed victims, anchor gate, nvidia-smi
sampler) are copied from yld_rl.py (job 962035); yld_rl.py / yld_rl_k.cu / yld_lat.py are not modified.
  partition : decode = 8-SM groups 0-4 (one green context, the same for every arm); pressurer = groups 5.. (lowest first):
              pm92 = groups 5..15 + remainder (92 SM, the 911704 / 962035 prefill partition), pm64 = 5..12, pm48 = 5..10,
              pm32 = 5..8, pm16 = 5..6. SM ids of every partition are logged; decode / pressurer overlap must be empty.
  victims   : spin, clk (burst-time SM clock via clock64 / %globaltimer), s8x4 (primary), v6_128, moe_128 (as yld_rl.py).
  loads     : pmK  : Triton fused_moe fp8 w8a8 block 128, M = 2048, E 128, top-8 uniform random routing, own 604 MB of expert
                     weights (as yld_lat.py pmoe, job 911704), on the K-SM pressurer stream. Grid is fixed by M; fewer SMs = slower.
              inf / c1800 / c1100 / c0500 : yld_rl_k.cu yk_rl streaming pressurer on the 92-SM stream (same-job stream curve;
                     caps calibrated once alone as in yld_rl.py).
  byte models for pmoe (pressurer GB/s): W = expert weights only (603,979,776 B / call, as 911704); the measured DRAM bytes per call
              (ncu, separate step in the job script, yld_pm_ncu.py) are applied in the analysis.
  gates (pre-registered): (1) s8x4 alone within 15% of YR_ANCHOR_GBS (4044) else exit 5; (2) s8x4 under pm92 on/alone within
              PM_G2 (0.68 +- 0.08, 911704 reproduction) else exit 5. Both only recorded (no exit) when PM_SMOKE=1.
usage: python yld_pm.py --out DIR  (env: YK_LIB, VP_GC_LIB, VP_V6_LIB, PM_SECS, PM_SECS_ALONE, PM_REPS, PM_BUDGET_S, PM_SMOKE,
                                    PM_SMS, PM_CAPS, YR_ANCHOR_GBS, X2_MODEL, VP_X4_TOPK)
"""
import argparse, ctypes, json, os, random, statistics, subprocess, sys, threading, time
import torch
from torch.cuda.streams import ExternalStream
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
T_START = time.time()
SMOKE = os.environ.get("PM_SMOKE", "0") == "1"
BUDGET = float(os.environ.get("PM_BUDGET_S", "120" if SMOKE else "420"))
SECS = float(os.environ.get("PM_SECS", "0.2" if SMOKE else "1.0"))
SECS_ALONE = float(os.environ.get("PM_SECS_ALONE", "0.15" if SMOKE else "0.6"))
REPS = int(os.environ.get("PM_REPS", "1" if SMOKE else "3"))
PMS = [int(x) for x in os.environ.get("PM_SMS", "92,64,48,32,16").split(",")]
CAPS = [float(x) for x in os.environ.get("PM_CAPS", "1800,1100,500").split(",")]
ANCHOR = float(os.environ.get("YR_ANCHOR_GBS", "4044"))
G2_LO, G2_HI = [float(x) for x in os.environ.get("PM_G2", "0.60,0.76").split(",")]
DUTY = [40.0, 60.0]
W_BYTES = 128 * (2 * 768 * 2048 + 2048 * 768)   # 603,979,776
dev = torch.device("cuda"); NSM = torch.cuda.get_device_properties(0).multi_processor_count
yk = ctypes.CDLL(os.environ["YK_LIB"]); yk.yk_rl_q_ns.restype = ctypes.c_float
gclib = ctypes.CDLL(os.environ.get("VP_GC_LIB", "vp_gc.so"))
def sp(s): return ctypes.c_void_p(s.cuda_stream)
def vp(t): return ctypes.c_void_p(t.data_ptr())
LOG = open(os.path.join(a.out, "ypm.jsonl"), "a")
def emit(d):
    print("arm " + json.dumps(d), flush=True); LOG.write(json.dumps(d) + "\n"); LOG.flush()
def el(): return f"{time.time() - T_START:.0f} s"
print(f"yld_pm: NSM {NSM}, smoke {SMOKE}, secs {SECS}/{SECS_ALONE}, reps {REPS}, pm SMs {PMS}, caps {CAPS}, budget {BUDGET}", flush=True)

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

# ---------------- partitions: decode = groups 0-4 (first call); pressurer streams per SM level
def smids_of(s):
    o = torch.full((4 * NSM,), -1, dtype=torch.int32, device=dev); yk.yk_smids(sp(s), 4 * NSM, vp(o)); torch.cuda.synchronize()
    return sorted(set(o.cpu().tolist()) - {-1})
gd = list(range(5))
def gc(gp):
    A_ = (ctypes.c_int * len(gp))(*gp); B_ = (ctypes.c_int * len(gd))(*gd)
    out = (ctypes.c_ulonglong * 2)(); sms = (ctypes.c_int * 2)()
    rc = gclib.vp_gc_streams(A_, len(gp), B_, len(gd), out, sms)
    return rc, out, sms
rc = None
for ng in (15, 16, 17):
    gp92 = list(range(5, ng + 1)); rc, out, sms = gc(gp92)
    if rc == 0: break
if rc != 0: print(f"STOP: green context failed rc {rc}", flush=True); sys.exit(6)
S_D = ExternalStream(stream_ptr=out[1], device=dev); ND = int(sms[1])
PS = {92: (ExternalStream(stream_ptr=out[0], device=dev), int(sms[0]), gp92)}
for K in PMS:
    if K == 92: continue
    gp = list(range(5, 5 + K // 8)); rc, o2, s2 = gc(gp)
    if rc != 0: print(f"STOP: green context for {K} SM failed rc {rc}", flush=True); sys.exit(6)
    PS[K] = (ExternalStream(stream_ptr=o2[0], device=dev), int(s2[0]), gp)
dsm = smids_of(S_D)
pinfo = dict(kind="partition", groups_decode=gd, ND=ND, decode_smids=dsm, pressurer={})
for K, (s, n, gp) in sorted(PS.items()):
    psm = smids_of(s); pinfo["pressurer"][str(K)] = dict(groups=gp, NP=n, smids=psm, overlap=sorted(set(dsm) & set(psm)))
    if n != K: print(f"STOP: pressurer partition for {K} has {n} SM", flush=True); sys.exit(6)
    if set(dsm) & set(psm): print(f"STOP: decode / pressurer {K} overlap", flush=True); sys.exit(6)
print(f"green: decode {ND} SM {dsm}; pressurer " + ", ".join(f"{K}:{v['NP']}" for K, v in pinfo['pressurer'].items()), flush=True)
emit(pinfo)
S_P = PS[92][0]; NP = PS[92][1]
sink = torch.zeros(64, dtype=torch.int32, device=dev); fsink = torch.zeros(4096, dtype=torch.float32, device=dev)
gen = torch.Generator(device=dev); gen.manual_seed(7)

MAXS = 40000
pb_d = torch.zeros(4 * MAXS + 8, dtype=torch.int64, device=dev); pb_p = torch.zeros(4 * 4096, dtype=torch.int64, device=dev)
cbuf = torch.zeros(2 * MAXS + 8, dtype=torch.int64, device=dev)
def probe(s, buf, i): yk.yk_probe(sp(s), vp(buf), i)

# ---------------- victims (as yld_rl.py)
SB = 256 << 20; sbuf = torch.empty(SB, dtype=torch.uint8, device=dev).fill_(3)
SPIN = [20000]
VICT = {}
VICT["spin"] = (lambda i: yk.yk_spin(sp(S_D), ND, SPIN[0], vp(fsink)), None)
VICT["s8x4"] = (lambda i: yk.yk_stream_u(sp(S_D), 4, ND * 8, vp(sbuf), ctypes.c_size_t(SB), vp(sink)), SB)
from sgl_kernel.flash_attn import flash_attn_with_kvcache as fa
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
set_global_server_args_for_scheduler(ServerArgs(model_path=os.environ.get("X2_MODEL", "/work/<user>/models/Qwen3-30B-A3B-Instruct-2507-FP8")))
from sglang.srt.layers.moe.moe_runner import MoeRunnerConfig
from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import fused_moe
from sglang.srt.layers.moe.topk import StandardTopKOutput
E, H, I, TOP = 128, 2048, 768, 8
HQ, HK, D = 32, 4, 128
mcfg = MoeRunnerConfig(inplace=True)
def add_v(name, fn, nb):
    try:
        with torch.cuda.stream(S_D):
            for _ in range(3): fn(0)
        torch.cuda.synchronize(); VICT[name] = (fn, nb); print(f"victim {name}: ok ({nb} B/call)", flush=True)
    except Exception as ex:
        print(f"victim {name}: FAILED {ex!r}", flush=True)
PG, CTX, BS = 256, 2048, 128
npg = CTX // PG; NPAGES = BS * npg + 8
kc = torch.randn(NPAGES, PG, HK, D, device=dev, dtype=torch.bfloat16, generator=gen); vc = torch.randn_like(kc)
ptab = torch.randperm(NPAGES - 8, device=dev, generator=gen).to(torch.int32).view(BS, npg).contiguous()
sl = torch.full((BS,), CTX, device=dev, dtype=torch.int32)
qd = torch.randn(BS, HQ, D, device=dev, dtype=torch.bfloat16, generator=gen)
try:
    from x3_v6py import V6
    k6 = V6(BS, HQ, D, 1, 1402, dev, 1, 0)
    add_v("v6_128", lambda i: k6(qd, kc, vc, ptab, sl, D ** -0.5), BS * CTX * HK * D * 2 * 2)
except Exception as ex:
    print(f"v6 setup FAILED {ex!r}", flush=True)
def moe_w():
    w1 = (torch.randn(E, 2 * I, H, device=dev) * 0.05).to(torch.float8_e4m3fn); w2 = (torch.randn(E, H, I, device=dev) * 0.05).to(torch.float8_e4m3fn)
    s1 = torch.rand(E, 2 * I // 128, H // 128, device=dev) * 0.01; s2 = torch.rand(E, H // 128, I // 128, device=dev) * 0.01
    return w1, w2, s1, s2
try:
    WD = moe_w()
    try:
        tkd = torch.load(os.environ.get("VP_X4_TOPK", "/work/<user>/vp/pqf_846929/topk/topk_ids_layer3_idx0.pt")).to(dev)[:BS].to(torch.int32)
        rsrc = "dump"
    except Exception as ex:
        tkd = torch.stack([torch.randperm(E, device=dev, generator=gen)[:TOP] for _ in range(BS)]).to(torch.int32); rsrc = f"uniform ({ex!r})"
    nexp = int(torch.unique(tkd).numel()); print(f"decode routing: {rsrc}, {nexp} distinct experts in {BS} rows", flush=True)
    rd = StandardTopKOutput(topk_weights=torch.full((BS, TOP), 1 / TOP, device=dev), topk_ids=tkd.contiguous(), router_logits=torch.zeros(BS, E, device=dev))
    xd0 = torch.randn(BS, H, device=dev, dtype=torch.bfloat16); xd = xd0.clone()
    def moe_dec(i):
        xd.copy_(xd0)
        fused_moe(xd, WD[0], WD[1], rd, moe_runner_config=mcfg, use_fp8_w8a8=True, w1_scale=WD[2], w2_scale=WD[3], block_shape=[128, 128])
    add_v("moe_128", moe_dec, nexp * 3 * I * H)
except Exception as ex:
    print(f"moe setup FAILED {ex!r}", flush=True)
with torch.cuda.stream(S_D):
    for _ in range(3): VICT["spin"][0](0)
    e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
    e0.record(S_D); VICT["spin"][0](0); e1.record(S_D); torch.cuda.synchronize()
    SPIN[0] = max(1000, int(SPIN[0] * 200.0 / (e0.elapsed_time(e1) * 1e3)))
print(f"spin iters {SPIN[0]}", flush=True)
VK, VG = {}, {}
for nm in list(VICT):
    fn, nb_ = VICT[nm]
    with torch.cuda.stream(S_D):
        for _ in range(2): fn(0)
        torch.cuda.synchronize()
        e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
        e0.record(S_D)
        for i in range(4): fn(i)
        e1.record(S_D); torch.cuda.synchronize(); tc = e0.elapsed_time(e1) / 4
        k = max(1, round(1.5 / tc)); gv = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gv, stream=S_D):
            for i in range(k): fn(i)
        torch.cuda.synchronize(); gv.replay(); torch.cuda.synchronize()
    VG[nm] = gv; VK[nm] = k
    extra = f", {nb_ / (tc * 1e-3) / 1e9:.0f} GB/s eager" if nb_ else ""
    print(f"victim {nm}: graph of {k} calls (eager {tc * 1e3:.1f} us{extra})", flush=True)
CLK_IT = 200000

# ---------------- loads
PSB = 1 << 30; psbuf = torch.empty(PSB, dtype=torch.uint8, device=dev).fill_(5)
PB = 8
WP = moe_w()
tkp = torch.stack([torch.randperm(E, device=dev, generator=gen)[:TOP] for _ in range(2048)]).to(torch.int32)
rp = StandardTopKOutput(topk_weights=torch.full((2048, TOP), 1 / TOP, device=dev), topk_ids=tkp, router_logits=torch.zeros(2048, E, device=dev))
xp0 = torch.randn(2048, H, device=dev, dtype=torch.bfloat16); xp = xp0.clone()
def pmoe_call():
    xp.copy_(xp0)
    fused_moe(xp, WP[0], WP[1], rp, moe_runner_config=mcfg, use_fp8_w8a8=True, w1_scale=WP[2], w2_scale=WP[3], block_shape=[128, 128])
def rl_fn(cap): return lambda: yk.yk_rl(sp(S_P), NP * PB, vp(psbuf), ctypes.c_size_t(PSB), ctypes.c_float(cap), vp(sink))
LSTREAM = {}
def tcall(fn, s, n=3):
    with torch.cuda.stream(s):
        fn(); fn(); torch.cuda.synchronize()
        e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
        e0.record(s)
        for _ in range(n): fn()
        e1.record(s); torch.cuda.synchronize()
    return e0.elapsed_time(e1) / n
L, LMETA, LBYTES = {}, {}, {}
for K in PMS:
    nm = f"pm{K:02d}"; L[nm] = pmoe_call; LSTREAM[nm] = PS[K][0]; LBYTES[nm] = W_BYTES; LMETA[nm] = dict(sms=K, groups=PS[K][2])
L["inf"] = rl_fn(0.0); LSTREAM["inf"] = S_P; LBYTES["inf"] = PSB; LMETA["inf"] = dict(nominal=0.0)
for c in CAPS:
    a1 = PSB / (tcall(rl_fn(c), S_P) * 1e-3) / 1e9; nom = c * c / a1; a2 = PSB / (tcall(rl_fn(nom), S_P) * 1e-3) / 1e9
    nm = f"c{int(c):04d}"; L[nm] = rl_fn(nom); LSTREAM[nm] = S_P; LBYTES[nm] = PSB
    LMETA[nm] = dict(target=c, first_achieved=round(a1), nominal=round(nom, 1), achieved=round(a2))
    print(f"cap {nm}: target {c:.0f}, first {a1:.0f} GB/s -> nominal {nom:.0f} -> {a2:.0f} GB/s alone", flush=True)
GRAPH, GMS, PCALL = {}, {}, {}
for name, fn in L.items():
    s = LSTREAM[name]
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
    LMETA[name].update(bytes_model=LBYTES[name], alone_eager_us=round(tc * 1e3, 1), alone_eager_GBs=round(LBYTES[name] / (tc * 1e-3) / 1e9),
                       graph_calls=k, graph_ms=round(GMS[name], 2), graph_call_us=round(GMS[name] / k * 1e3, 1))
    print(f"load {name}: call {tc * 1e3:.0f} us ({LBYTES[name] / (tc * 1e-3) / 1e9:.0f} GB/s model bytes, alone eager), graph of {k} = {GMS[name]:.2f} ms", flush=True)
emit(dict(kind="loadcal", loads=LMETA, w_bytes=W_BYTES))

def arm(vname, lname, secs, rep):
    isclk = vname == "clk"
    fn = None if vname == "none" else ((lambda i: yk.yk_clk(sp(S_D), CLK_IT, vp(cbuf), i)) if isclk else (lambda i: VG[vname].replay()))
    R = max(1, round(DUTY[0] / GMS[lname])) if lname != "none" else 0
    sP = LSTREAM.get(lname)
    samples, rev = [], []
    last = None; bev = None; off_until = 0.0; nb = 0
    torch.cuda.synchronize(); t0 = time.time(); t_end = t0 + secs
    while True:
        now = time.time()
        if lname != "none":
            if bev is None and now >= off_until and now < t_end and 2 * nb + 2 <= pb_p.numel() // 2:
                with torch.cuda.stream(sP):
                    probe(sP, pb_p, 2 * nb); e0 = torch.cuda.Event(enable_timing=True); e0.record(sP)
                    for _ in range(R): GRAPH[lname].replay()
                    e1 = torch.cuda.Event(enable_timing=True); e1.record(sP); probe(sP, pb_p, 2 * nb + 1)
                rev.append((e0, e1)); bev = e1; nb += 1
            elif bev is not None and bev.query():
                bev = None; off_until = time.time() + DUTY[1] / 1000.0
        if fn is not None and now < t_end and len(samples) < MAXS and (last is None or last.query()):
            i = len(samples)
            with torch.cuda.stream(S_D):
                probe(S_D, pb_d, 2 * i); torch.cuda._sleep(40000)
                e0 = torch.cuda.Event(enable_timing=True); e0.record(S_D)
                fn(i)
                e1 = torch.cuda.Event(enable_timing=True); e1.record(S_D); probe(S_D, pb_d, 2 * i + 1)
            samples.append((e0, e1)); last = e1
        elif now >= t_end and bev is None:
            break
        elif fn is None:
            time.sleep(0.0002)
    torch.cuda.synchronize(); t1 = time.time()
    r = dict(kind="arm", victim=vname, load=lname, rep=rep, duty=list(DUTY), secs=round(t1 - t0, 2))
    r.update(smi_window(t0 + 0.05, t1))
    B = []
    if lname != "none":
        P = pb_p[:4 * nb].view(-1, 2)[:, 0].cpu().tolist(); B = [(P[2 * b], P[2 * b + 1]) for b in range(nb)]
        bms = [x.elapsed_time(y) for x, y in rev]; pc = statistics.median(bms) / (R * PCALL[lname][0])
        r.update(n_burst=nb, burst_ms=round(statistics.median(bms), 2), pre_call_us=round(pc * 1e3, 1), R=R,
                 load_GBs_in_arm=round(LBYTES[lname] / (pc * 1e-3) / 1e9))
    if fn is not None:
        n = len(samples); Pd = pb_d[:4 * n].view(-1, 2)[:, 0].cpu().tolist()
        us = [x.elapsed_time(y) * 1e3 / VK.get(vname, 1) for x, y in samples]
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
        r.update(K=VK.get(vname, 1), n=n, n_on=len(on), n_off=len(off), us_all=med(allix), us_on=med(on), us_off=med(off))
        if isclk:
            r.update(MHz_all=med(allix, cyc) / med(allix) if n else None, MHz_on=(med(on, cyc) / med(on)) if on else None)
        nb_ = VICT.get(vname, (None, None))[1]
        if nb_:
            r.update(GBs_on=nb_ / med(on) / 1e3 if on else None, GBs_off=nb_ / med(off) / 1e3 if off else None, GBs_all=nb_ / med(allix) / 1e3)
    return r

# ---------------- gates (pre-registered)
ga = arm("s8x4", "none", SECS_ALONE, -1)
ok = abs(ga["GBs_all"] / ANCHOR - 1) <= 0.15
emit(dict(kind="gate", s8x4_GBs=round(ga["GBs_all"]), anchor=ANCHOR, ok=ok, smoke=SMOKE))
print(f"gate 1: s8x4 {ga['GBs_all']:.0f} GB/s (anchor {ANCHOR:.0f}, {ga['GBs_all'] / ANCHOR - 1:+.1%}) -> ok {ok}", flush=True)
if not ok and not SMOKE:
    print("STOP: gate 1 failed (pre-registered) -> no load arms", flush=True); sys.exit(5)
if "pm92" in L:
    g2 = arm("s8x4", "pm92", SECS, -1)
    rr = (g2["GBs_on"] / ga["GBs_all"]) if g2.get("GBs_on") else None
    ok2 = rr is not None and G2_LO <= rr <= G2_HI
    emit(dict(kind="gate2", s8x4_pm92_on_alone=rr, lo=G2_LO, hi=G2_HI, pm92_in_arm_W_GBs=g2.get("load_GBs_in_arm"), ok=ok2, smoke=SMOKE))
    print(f"gate 2: s8x4 | pm92 on/alone {rr} (pre-registered {G2_LO}-{G2_HI}) -> ok {ok2}", flush=True)
    if not ok2 and not SMOKE:
        print("STOP: gate 2 failed (pre-registered) -> no further arms", flush=True); sys.exit(5)
vict = list(VICT) + ["clk"]
SKIP = []
for rep in range(REPS):
    print(f"== rep {rep} {time.strftime('%T')} ({el()})", flush=True)
    cells = [(v, "none") for v in vict] + [(v, l) for v in vict for l in L] + [("none", l) for l in L]
    random.Random(rep * 131 + 17).shuffle(cells)
    for v, l in cells:
        if time.time() - T_START > BUDGET: SKIP.append((v, l)); continue
        try:
            emit(arm(v, l, SECS_ALONE if l == "none" else SECS, rep))
        except Exception as ex:
            print(f"arm {v}|{l} FAILED {ex!r}", flush=True)
print(f"ypm done {el()}, skipped {len(SKIP)} arms (budget {BUDGET:.0f} s)", flush=True)
