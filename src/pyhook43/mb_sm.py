"""mb_sm.py -- G3 microbench M6-M8 (pd/MEASURE.md "G3 M6-M8"; single GPU; user decisions 12-05).
M6 SM axis: side check -> sm_place.split -> green contexts part (92 SM) / pm@40 (40 SM). An emulated prefill graph (48 fused_moe
   calls, 2048 tokens, with an SM-id recording kernel at the start and at the end inside the graph) is captured on the whole-card
   stream, and once more on each green-context stream. Checks: (a) SM ids recorded during REPLAY are a subset of the context's
   SM set (vp_gc_smids of an eager launch on that stream AND the group table), whole-card graph uses > 92 SMs; (b) replay time
   part / pm@40 / whole (pm@40 must be > 1.5x whole). Memory increment (cudaMemGetInfo) and capture time of each extra capture,
   with its own pool and with the whole-card graph's pool shared.
M7 host lead limit k: layer loop (1-call graph piece + eager break, 48 layers, 2048 tok); before launching layer i the host waits
   (event synchronize) until at most k launched layers are unfinished. k in 1, 2, 4, 8, 16, inf: pass time vs unlimited
   (overhead), and switch lag: the host switches the duty 1 -> 0.55 as soon as it sees >= 16 layers completed; lag = layers (and
   ms) from the GPU position at the switch to the first slowed layer (inf: the switch can only act on the next call).
M8 online duty calibration (pace.Calib, k_mark2 / k_pace_rel2): targets 0.85 / 0.70 / 0.55 / 0.40 at T = 512 and 2048; 6 passes
   with calibration updates after each pass, then 6 measured passes: actual duty = plain / paced, vs the uncalibrated error.
Stage smoke first (exit 8). Output --out DIR (m6.jsonl)."""
import argparse, ctypes, json, math, os, statistics as st, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pace import Pacer, Calib
import sm_place, yld_place, yld_side
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--smoke", type=int, default=0); a = ap.parse_args()
os.makedirs(a.out, exist_ok=True); OUTF = open(os.path.join(a.out, "m6.jsonl"), "w")
def emit(d): OUTF.write(json.dumps(d) + "\n"); OUTF.flush(); print("res " + json.dumps(d), flush=True)
def stop(msg): print(f"STOP: {msg}", flush=True); emit(dict(kind="stop", msg=msg)); sys.exit(8)
dev = torch.device("cuda", 0); torch.cuda.set_device(dev); gen = torch.Generator(device=dev); gen.manual_seed(5)
SIDE = yld_side.side_check(dev, lib=os.environ["YS_LIB"])
SPL = sm_place.split(SIDE)
emit(dict(kind="side", usable=yld_place.side_valid(SIDE), gap_A=SIDE.get("gap_A"), n_amb=SIDE.get("n_amb"), agree=SIDE.get("agree"), split=SPL))
gc = ctypes.CDLL(os.environ["VP_GC_LIB"])
A_ = (ctypes.c_int * len(SPL["part"]))(*SPL["part"]); B_ = (ctypes.c_int * len(SPL["p40"]))(*SPL["p40"])
o = (ctypes.c_ulonglong * 2)(); nn = (ctypes.c_int * 2)()
rc = gc.vp_gc_streams(A_, len(SPL["part"]), B_, len(SPL["p40"]), o, nn)
if rc != 0: stop(f"vp_gc_streams rc {rc}")
GS = {"part": torch.cuda.ExternalStream(stream_ptr=o[0], device=dev), "pm@40": torch.cuda.ExternalStream(stream_ptr=o[1], device=dev)}
TABLE = {"part": {s for g in SPL["part"] for s in yld_place.grp_smids(g)}, "pm@40": {s for g in SPL["p40"] for s in yld_place.grp_smids(g)}}
def gc_ids(s):
    buf = (ctypes.c_int * 264)(); n = gc.vp_gc_smids(ctypes.c_ulonglong(s.cuda_stream), buf, 264); return set(buf[i] for i in range(max(0, n)))
EAGER = {k: gc_ids(s) for k, s in GS.items()}
emit(dict(kind="gc", sm=dict(part=int(nn[0]), p40=int(nn[1])), eager_ids_match_table={k: EAGER[k] == TABLE[k] for k in GS}, n_eager={k: len(v) for k, v in EAGER.items()}))
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
set_global_server_args_for_scheduler(ServerArgs(model_path=os.environ.get("X2_MODEL", "/work/<user>/models/Qwen3-30B-A3B-Instruct-2507-FP8")))
from sglang.srt.layers.moe.moe_runner import MoeRunnerConfig
from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import fused_moe
from sglang.srt.layers.moe.topk import StandardTopKOutput
E, H, I, TOP = 128, 2048, 768, 8
mcfg = MoeRunnerConfig(inplace=True)
w1 = (torch.randn(E, 2 * I, H, device=dev) * 0.05).to(torch.float8_e4m3fn); w2 = (torch.randn(E, H, I, device=dev) * 0.05).to(torch.float8_e4m3fn)
s1 = torch.rand(E, 2 * I // 128, H // 128, device=dev) * 0.01; s2 = torch.rand(E, H // 128, I // 128, device=dev) * 0.01
KEEP = []
def mk_moe(T):
    tk = torch.stack([torch.randperm(E, device=dev, generator=gen)[:TOP] for _ in range(T)]).to(torch.int32)
    rp = StandardTopKOutput(topk_weights=torch.full((T, TOP), 1 / TOP, device=dev), topk_ids=tk, router_logits=torch.zeros(T, E, device=dev))
    x0 = torch.randn(T, H, device=dev, dtype=torch.bfloat16); x = x0.clone(); KEEP.append((x, x0, rp, tk))
    def moe(): x.copy_(x0); fused_moe(x, w1, w2, rp, moe_runner_config=mcfg, use_fp8_w8a8=True, w1_scale=s1, w2_scale=s2, block_shape=[128, 128])
    return moe
P = Pacer(4); S = torch.cuda.Stream(dev); moe = mk_moe(2048)
for s_ in [S] + list(GS.values()):
    with torch.cuda.stream(s_):
        for _ in range(2): moe()
torch.cuda.synchronize()
NL = 8 if a.smoke else 48; NB = 4 * 132
SMB = {k: torch.full((2, NB), -1, dtype=torch.int32, device=dev) for k in ("whole", "part", "pm@40")}
def capture(key, s, pool=None):
    torch.cuda.synchronize(); f0, _ = torch.cuda.mem_get_info(); t0 = time.perf_counter()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(s):
        with torch.cuda.graph(g, stream=s, pool=pool):
            P.smids(s, NB, SMB[key][0].data_ptr())
            for _ in range(NL): moe()
            P.smids(s, NB, SMB[key][1].data_ptr())
    torch.cuda.synchronize(); f1, _ = torch.cuda.mem_get_info()
    return g, dict(mem_mb=(f0 - f1) / 2**20, cap_s=time.perf_counter() - t0)
def treplay(g, s, n):
    ts = []
    for _ in range(n):
        with torch.cuda.stream(s):
            e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True); e0.record(s); g.replay(); e1.record(s)
        e1.synchronize(); ts.append(e0.elapsed_time(e1))
    return st.median(ts)
GW, cw = capture("whole", S)
GP, cp = capture("part", GS["part"]); G4, c4 = capture("pm@40", GS["pm@40"])
GP2, cp2 = capture("part", GS["part"], pool=GW.pool()); G42, c42 = capture("pm@40", GS["pm@40"], pool=GW.pool())
res = {}
for key, g, s in (("whole", GW, S), ("part", GP, GS["part"]), ("pm@40", G4, GS["pm@40"]), ("part_shared", GP2, GS["part"]), ("pm@40_shared", G42, GS["pm@40"])):
    k0 = key.replace("_shared", ""); SMB[k0].fill_(-1); t = treplay(g, s, 3 if a.smoke else 8)
    ids = set(SMB[k0].flatten().cpu().tolist()) - {-1}
    ok = (len(ids) > 92) if k0 == "whole" else (ids <= TABLE[k0] and ids <= EAGER[k0])
    res[key] = dict(t_ms=t, n_ids=len(ids), subset_ok=ok, outside=sorted(ids - TABLE[k0])[:12] if k0 != "whole" else None)
emit(dict(kind="M6", layers=NL, capture=dict(whole=cw, part=cp, p40=c4, part_shared_pool=cp2, p40_shared_pool=c42), replay=res,
          ratio_p40=res["pm@40"]["t_ms"] / res["whole"]["t_ms"], ratio_part=res["part"]["t_ms"] / res["whole"]["t_ms"]))
if not all(v["subset_ok"] for v in res.values()): stop("a graph ran outside its SM set (or the whole-card graph did not spread)")
if res["pm@40"]["t_ms"] < 1.5 * res["whole"]["t_ms"]: stop("pm@40 graph is not slower than whole-card: SM set not effective")
del GW, GP, G4, GP2, G42; torch.cuda.synchronize()
# ---- M7 / M8: layer loop
PIECE = {}
for T in (2048, 512):
    m = moe if T == 2048 else mk_moe(T); g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(S):
        m()
        with torch.cuda.graph(g, stream=S): m()
    torch.cuda.synchronize(); PIECE[T] = g
L = 48
def run_pass(T, k=None, calib=False, switch_at=None, per_layer=False):
    """k: max unfinished launched layers (None = unlimited). calib: use mark2 / pace_rel2 (else mark / pace_rel). Pacing as pyhook43
    'layer': at each break, pace (if a mark exists in this pass) then mark; nothing when the slot is 0."""
    g = PIECE[T]; evs = []; lag = None; marked = False; sw = None
    with torch.cuda.stream(S):
        e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True); e0.record(S)
        for i in range(L):
            if k is not None and len(evs) >= k:
                evs[-k].synchronize()   # events complete in order -> at most k-1 launched layers unfinished before this launch
            g.replay()
            if switch_at is not None and sw is None:
                done = sum(1 for e in evs if e.query())
                if done >= switch_at: P.set_rel(0, 0.55); sw = (i, done)
            if P.get(0) != 0:
                if calib:
                    if marked: P.pace_rel2(S, 0)
                    P.mark2(S, 0, acc_on=marked)
                else:
                    if marked: P.pace_rel(S, 0)
                    P.mark(S, 0)
                marked = True
            ev = torch.cuda.Event(enable_timing=True); ev.record(S); evs.append(ev)
        e1.record(S)
    e1.synchronize(); out = dict(ms=e0.elapsed_time(e1))
    if switch_at is not None:
        dts = [e0.elapsed_time(evs[0])] + [evs[j - 1].elapsed_time(evs[j]) for j in range(1, L)]
        base = st.median(dts[:max(2, switch_at)])
        if sw is None:
            out.update(switched=False)
        else:
            slow = [j for j in range(sw[1], L) if dts[j] > 1.4 * base]
            fs = slow[0] if slow else None
            out.update(switched=True, launch_idx=sw[0], gpu_done=sw[1], first_slow=fs, lag_layers=(fs - sw[1] if fs is not None else None),
                       lag_ms=(sum(dts[sw[1]:fs]) if fs is not None else None), base_ms=base)
    return out
for T in (2048, 512):
    for _ in range(2): run_pass(T)
# M7
P.set(0, 0); KS = [1, 2, 4, 8] if a.smoke else [1, 2, 4, 8, 16, None]; N7 = 3 if a.smoke else 12
ref = st.median([run_pass(2048)["ms"] for _ in range(N7)])
rows = []
for kk in KS:
    t = st.median([run_pass(2048, k=kk)["ms"] for _ in range(N7)])
    sws = []
    for _ in range(2 if a.smoke else 5):
        P.set(0, 0); sws.append(run_pass(2048, k=kk, switch_at=16)); P.set(0, 0)
    lagl = [x["lag_layers"] for x in sws if x.get("lag_layers") is not None]; lagm = [x["lag_ms"] for x in sws if x.get("lag_ms") is not None]
    rows.append(dict(k=kk if kk is not None else "inf", ms=t, overhead=t / ref - 1, switched=sum(1 for x in sws if x.get("switched")), n=len(sws),
                     lag_layers=(st.median(lagl) if lagl else None), lag_ms=(st.median(lagm) if lagm else None), raw=sws))
emit(dict(kind="M7", ref_ms=ref, rows=rows))
# M8
rows = []
for T in (2048, 512):
    for d in ((0.55,) if a.smoke else (0.85, 0.70, 0.55, 0.40)):
        P.set(0, 0); plain = st.median([run_pass(T)["ms"] for _ in range(5)])
        P.set_rel(0, d); raw = st.median([run_pass(T)["ms"] for _ in range(5)])
        C = Calib(P, 0); C.set_target(d); hist = []
        for _ in range(3 if a.smoke else 6): run_pass(T, calib=True); hist.append((C.update(), C.c))
        cal = st.median([run_pass(T, calib=True)["ms"] for _ in range(5)]); P.set(0, 0)
        rows.append(dict(T=T, target=d, duty_uncal=plain / raw, duty_cal=plain / cal, err_uncal=plain / raw - d, err_cal=plain / cal - d, c=C.c, hist=hist))
emit(dict(kind="M8", rows=rows))
print("== M6-M8 done", flush=True)
