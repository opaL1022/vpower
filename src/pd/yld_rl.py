"""yld_rl.py -- "limit traffic, not memory space": cap a prefill-type pressurer's HBM traffic in software (per-warp token
bucket inside the streaming kernel, yld_rl_k.cu yk_rl) and measure how much a decode-type victim gets back, how much the
pressurer slows down, and whether the trade beats pure redistribution (2026-12-04).
Pre-registration: pd/MEASURE.md "只切流量、不切記憶體空間：施壓者 HBM 流量限流".
Harness mechanics (green-context partition, %globaltimer probes, ON/OFF bursts, graph-timed victims, nvidia-smi sampler)
are copied from yld_lat.py (job 911704) / yld_mp2.py; yld_lat.py and yld_k.cu are not modified.
  partition : decode = 8-SM groups 0-4 (as 911704: mixed sides), prefill = the rest (92 SM). SM ids of both are logged.
  victims   : spin, clk (burst-time SM clock), s8x4 (yk_stream_u U4, 8 blk/SM, 256 MB; anchor = 911704's 4,044 GB/s),
              v6_128 (x3_v6, ctx 2048, page 256), moe_128 (Triton fused_moe fp8, real top-8 dump).
  loads     : pressurer = yk_rl on 92 SM x 8 blk/SM x U4 over its own 1 GB buffer:
                inf   : no pacing code (plain unlimited)
                c99k  : pacing code active, non-binding cap 99,000 GB/s (overhead control)
                c1800 / c1400 / c1100 / c0800 / c0500 : capped; nominal cap calibrated ONCE alone (nominal' = target^2 / achieved)
              pstr  : unpaced yk_stream_u with the (blocks/SM, U) whose alone GB/s is closest to 1,800 (911704's pstr; second anchor
                      and "lighter kernel" vs "token bucket" at the same alone rate).
  anchor gate before any load arm: s8x4 alone within 15% of YR_ANCHOR_GBS (4044) else exit 5 (pre-registered stop).
usage: python yld_rl.py --out DIR   (env: YK_LIB, VP_GC_LIB, VP_V6_LIB, YR_SECS, YR_SECS_ALONE, YR_REPS, YR_BUDGET_S, YR_SMOKE,
                                     YR_CAPS, YR_ANCHOR_GBS, X2_MODEL, VP_X4_TOPK)
"""
import argparse, ctypes, json, os, random, statistics, subprocess, sys, threading, time
import torch
from torch.cuda.streams import ExternalStream
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
T_START = time.time()
SMOKE = os.environ.get("YR_SMOKE", "0") == "1"
BUDGET = float(os.environ.get("YR_BUDGET_S", "150" if SMOKE else "600"))
SECS = float(os.environ.get("YR_SECS", "0.2" if SMOKE else "1.0"))
SECS_ALONE = float(os.environ.get("YR_SECS_ALONE", "0.15" if SMOKE else "0.6"))
REPS = int(os.environ.get("YR_REPS", "1" if SMOKE else "3"))
CAPS = [float(x) for x in os.environ.get("YR_CAPS", "1800,1400,1100,800,500").split(",")]
ANCHOR = float(os.environ.get("YR_ANCHOR_GBS", "4044"))
DUTY = [40.0, 60.0]   # fixed as 911704 (ON ms / OFF ms)
dev = torch.device("cuda"); NSM = torch.cuda.get_device_properties(0).multi_processor_count
yk = ctypes.CDLL(os.environ["YK_LIB"]); yk.yk_rl_q_ns.restype = ctypes.c_float
gclib = ctypes.CDLL(os.environ.get("VP_GC_LIB", "vp_gc.so"))
def sp(s): return ctypes.c_void_p(s.cuda_stream)
def vp(t): return ctypes.c_void_p(t.data_ptr())
LOG = open(os.path.join(a.out, "yrl.jsonl"), "a")
def emit(d):
    print("arm " + json.dumps(d), flush=True); LOG.write(json.dumps(d) + "\n"); LOG.flush()
def el(): return f"{time.time() - T_START:.0f} s"
print(f"yld_rl: NSM {NSM}, smoke {SMOKE}, secs {SECS}/{SECS_ALONE}, reps {REPS}, caps {CAPS}, budget {BUDGET}", flush=True)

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

# ---------------- partition: decode = groups 0-4, prefill = groups 5..ng (as yld_lat.py)
g = 5
for ng in (15, 16, 17):
    gd = list(range(g)); gp = list(range(g, ng + 1))
    A_ = (ctypes.c_int * len(gp))(*gp); B_ = (ctypes.c_int * len(gd))(*gd)
    out = (ctypes.c_ulonglong * 2)(); sms = (ctypes.c_int * 2)()
    rc = gclib.vp_gc_streams(A_, len(gp), B_, len(gd), out, sms)
    if rc == 0: break
if rc != 0: print(f"STOP: green context failed rc {rc}", flush=True); sys.exit(6)
S_D = ExternalStream(stream_ptr=out[1], device=dev); S_P = ExternalStream(stream_ptr=out[0], device=dev)
ND, NP = int(sms[1]), int(sms[0])
def smids_of(s):
    o = torch.full((4 * NSM,), -1, dtype=torch.int32, device=dev); yk.yk_smids(sp(s), 4 * NSM, vp(o)); torch.cuda.synchronize()
    return sorted(set(o.cpu().tolist()) - {-1})
dsm, psm = smids_of(S_D), smids_of(S_P)
pinfo = dict(kind="partition", groups_decode=gd, groups_prefill=gp, ND=ND, NP=NP, decode_smids=dsm, n_prefill_smids=len(psm),
             overlap=sorted(set(dsm) & set(psm)))
print(f"green: decode {ND} SM {dsm}; prefill {NP} SM", flush=True); emit(pinfo)
sink = torch.zeros(64, dtype=torch.int32, device=dev); fsink = torch.zeros(4096, dtype=torch.float32, device=dev)
gen = torch.Generator(device=dev); gen.manual_seed(7)

# ---------------- timer resolution / __nanosleep accuracy (provenance for the pacing quantum)
tpb = torch.zeros(32, dtype=torch.int64, device=dev)
with torch.cuda.stream(S_P): yk.yk_tprobe(sp(S_P), 20000, vp(tpb))
torch.cuda.synchronize(); tp = tpb.cpu().tolist()
tinfo = dict(kind="tprobe", timer_min_delta_ns=tp[0], nanosleep=[[tp[1 + 2 * k], tp[2 + 2 * k]] for k in range(8)])
print("tprobe: " + json.dumps(tinfo), flush=True); emit(tinfo)

# ---------------- probes
MAXS = 40000
pb_d = torch.zeros(4 * MAXS + 8, dtype=torch.int64, device=dev); pb_p = torch.zeros(4 * 4096, dtype=torch.int64, device=dev)
cbuf = torch.zeros(2 * MAXS + 8, dtype=torch.int64, device=dev)
def probe(s, buf, i): yk.yk_probe(sp(s), vp(buf), i)

# ---------------- victims
SB = 256 << 20; sbuf = torch.empty(SB, dtype=torch.uint8, device=dev).fill_(3)
SPIN = [20000]
VICT = {}   # name -> (fn(i) on S_D, bytes per call or None)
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
    if "v6_128" in VICT:
        with torch.cuda.stream(S_D):
            o6 = k6(qd, kc, vc, ptab, sl, D ** -0.5).float()
            of = fa(q=qd.view(BS, 1, HQ, D), k_cache=kc, v_cache=vc, page_table=ptab, cache_seqlens=sl, max_seqlen_q=1,
                    softmax_scale=D ** -0.5, causal=True).view(BS, HQ, D).float()
        torch.cuda.synchronize(); print(f"v6_128 vs FA3 max_rel {float((o6 - of).abs().max() / of.abs().max()):.2e}", flush=True)
except Exception as ex:
    print(f"v6 setup FAILED {ex!r}", flush=True)
try:
    w1 = (torch.randn(E, 2 * I, H, device=dev) * 0.05).to(torch.float8_e4m3fn); w2 = (torch.randn(E, H, I, device=dev) * 0.05).to(torch.float8_e4m3fn)
    s1 = torch.rand(E, 2 * I // 128, H // 128, device=dev) * 0.01; s2 = torch.rand(E, H // 128, I // 128, device=dev) * 0.01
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
        fused_moe(xd, w1, w2, rd, moe_runner_config=mcfg, use_fp8_w8a8=True, w1_scale=s1, w2_scale=s2, block_shape=[128, 128])
    add_v("moe_128", moe_dec, nexp * 3 * I * H)    # estimate: distinct experts x (w1 + w2) fp8 bytes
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

# ---------------- loads (pressurer on S_P, 92 SM)
PSB = 1 << 30; psbuf = torch.empty(PSB, dtype=torch.uint8, device=dev).fill_(5)
PB = 8   # blocks per SM for yk_rl
def rl_fn(cap): return lambda: yk.yk_rl(sp(S_P), NP * PB, vp(psbuf), ctypes.c_size_t(PSB), ctypes.c_float(cap), vp(sink))
def tcall(fn, n=3):
    with torch.cuda.stream(S_P):
        fn(); fn(); torch.cuda.synchronize()
        e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
        e0.record(S_P)
        for _ in range(n): fn()
        e1.record(S_P); torch.cuda.synchronize()
    return e0.elapsed_time(e1) / n
def gbs(ms): return PSB / (ms * 1e-3) / 1e9
L = {"inf": rl_fn(0.0), "c99k": rl_fn(99000.0)}
LMETA = {"inf": dict(nominal=0.0), "c99k": dict(nominal=99000.0)}
for c in CAPS:
    a1 = gbs(tcall(rl_fn(c))); nom = c * c / a1; a2 = gbs(tcall(rl_fn(nom)))
    nm = f"c{int(c):04d}"; L[nm] = rl_fn(nom)
    LMETA[nm] = dict(target=c, first_achieved=round(a1), nominal=round(nom, 1), achieved=round(a2), q_ns=round(float(yk.yk_rl_q_ns(NP * PB, ctypes.c_float(nom))), 1))
    print(f"cap {nm}: target {c:.0f}, first {a1:.0f} GB/s -> nominal {nom:.0f} -> {a2:.0f} GB/s alone (q {LMETA[nm]['q_ns']} ns/iter/warp)", flush=True)
cal = {}
for bu in ((1, 1), (2, 1), (4, 1), (1, 4)):
    cal[bu] = gbs(tcall(lambda bu=bu: yk.yk_stream_u(sp(S_P), bu[1], NP * bu[0], vp(psbuf), ctypes.c_size_t(PSB), vp(sink))))
PST = min(cal, key=lambda k: abs(cal[k] - 1800))
L["pstr"] = lambda: yk.yk_stream_u(sp(S_P), PST[1], NP * PST[0], vp(psbuf), ctypes.c_size_t(PSB), vp(sink))
LMETA["pstr"] = dict(bu=list(PST), cal={str(k): round(v) for k, v in cal.items()})
print("pstr calibration (blocks/SM, U) -> GB/s alone: " + ", ".join(f"{k}:{v:.0f}" for k, v in cal.items()) + f"; using {PST}", flush=True)
GRAPH, GMS, PCALL = {}, {}, {}
for name, fn in L.items():
    tc = tcall(fn); k = max(1, round(8.0 / tc))
    with torch.cuda.stream(S_P):
        gph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gph, stream=S_P):
            for _ in range(k): fn()
        torch.cuda.synchronize(); gph.replay(); gph.replay(); torch.cuda.synchronize()
        e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
        e0.record(S_P)
        for _ in range(3): gph.replay()
        e1.record(S_P); torch.cuda.synchronize()
    GRAPH[name] = gph; GMS[name] = e0.elapsed_time(e1) / 3; PCALL[name] = (k, tc)
    LMETA[name].update(alone_eager_GBs=round(gbs(tc)), graph_calls=k, graph_ms=round(GMS[name], 2))
    print(f"load {name}: call {tc * 1e3:.0f} us ({gbs(tc):.0f} GB/s alone eager), graph of {k} = {GMS[name]:.2f} ms", flush=True)
emit(dict(kind="loadcal", loads=LMETA))

def arm(vname, lname, secs, rep):
    isclk = vname == "clk"
    fn = None if vname == "none" else ((lambda i: yk.yk_clk(sp(S_D), CLK_IT, vp(cbuf), i)) if isclk else (lambda i: VG[vname].replay()))
    R = max(1, round(DUTY[0] / GMS[lname])) if lname != "none" else 0
    samples, rev = [], []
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
        r.update(n_burst=nb, burst_ms=round(statistics.median(bms), 2), pre_call_us=round(pc * 1e3, 1), R=R, load_GBs_in_arm=round(gbs(pc)))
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

# ---------------- anchor gate (pre-registered): before any load arm
ga = arm("s8x4", "none", SECS_ALONE, -1)
ok = abs(ga["GBs_all"] / ANCHOR - 1) <= 0.15
emit(dict(kind="gate", s8x4_GBs=round(ga["GBs_all"]), anchor=ANCHOR, ok=ok, smoke=SMOKE))
print(f"anchor gate: s8x4 {ga['GBs_all']:.0f} GB/s (anchor {ANCHOR:.0f}, {ga['GBs_all'] / ANCHOR - 1:+.1%}) -> ok {ok}", flush=True)
if not ok and not SMOKE:
    print("STOP: anchor gate failed (pre-registered) -> no load arms", flush=True); sys.exit(5)
vict = list(VICT) + ["clk"]
SKIP = []
for rep in range(REPS):
    print(f"== rep {rep} {time.strftime('%T')} ({el()})", flush=True)
    cells = [(v, "none") for v in vict] + [(v, l) for v in vict for l in L] + [("none", l) for l in L]
    random.Random(rep * 101 + 9).shuffle(cells)
    for v, l in cells:
        if time.time() - T_START > BUDGET: SKIP.append((v, l)); continue
        try:
            emit(arm(v, l, SECS_ALONE if l == "none" else SECS, rep))
        except Exception as ex:
            print(f"arm {v}|{l} FAILED {ex!r}", flush=True)
print(f"yrl done {el()}, skipped {len(SKIP)} arms (budget {BUDGET:.0f} s)", flush=True)
