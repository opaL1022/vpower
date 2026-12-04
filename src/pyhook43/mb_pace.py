"""mb_pace.py -- G3 microbench M1 (pd/MEASURE.md "G3 M1"; single GPU). The serving prefill fused_moe (Qwen3-30B-A3B FP8 shapes,
2048 tokens, as yld_g2b pmoe) captured L times in a CUDA graph, with and without k_pace (vp_pace.cu) after each call.
  M1 overhead at infinity: graph B (pace, ns = 0) and graph C (mark + pace_rel, f = 0) vs graph A (plain), rotated order, median.
  M2 duty accuracy: graph B with ns from the measured per-call time, and graph C (relative mode, no host timing), duty 0.85 / 0.70 /
     0.55 / 0.40, changed between replays (no re-capture); also C at T = 512 tokens with the same f (size independence).
  M3 eager: L eager calls with / without a pace launch (ns = 0).
  M4 green context: graph B replayed on a 92-SM and a 40-SM green-context stream (vp_gc.so), runs and is slower than whole-card.
Stage 1 = smoke (few reps; exit 8 if a check fails); stage 2 = measurement. Output: --out DIR (mb.jsonl, printed summary)."""
import argparse, ctypes, json, math, os, statistics as st, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pace import Pacer
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--layers", type=int, default=24); a = ap.parse_args()
os.makedirs(a.out, exist_ok=True); OUTF = open(os.path.join(a.out, "mb.jsonl"), "w")
def emit(d): OUTF.write(json.dumps(d) + "\n"); OUTF.flush(); print("res " + json.dumps(d), flush=True)
dev = torch.device("cuda", 0); torch.cuda.set_device(dev); gen = torch.Generator(device=dev); gen.manual_seed(5)
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
set_global_server_args_for_scheduler(ServerArgs(model_path=os.environ.get("X2_MODEL", "/work/<user>/models/Qwen3-30B-A3B-Instruct-2507-FP8")))
from sglang.srt.layers.moe.moe_runner import MoeRunnerConfig
from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import fused_moe
from sglang.srt.layers.moe.topk import StandardTopKOutput
E, H, I, TOP, T = 128, 2048, 768, 8, 2048
mcfg = MoeRunnerConfig(inplace=True)
w1 = (torch.randn(E, 2 * I, H, device=dev) * 0.05).to(torch.float8_e4m3fn); w2 = (torch.randn(E, H, I, device=dev) * 0.05).to(torch.float8_e4m3fn)
s1 = torch.rand(E, 2 * I // 128, H // 128, device=dev) * 0.01; s2 = torch.rand(E, H // 128, I // 128, device=dev) * 0.01
tk = torch.stack([torch.randperm(E, device=dev, generator=gen)[:TOP] for _ in range(T)]).to(torch.int32)
rp = StandardTopKOutput(topk_weights=torch.full((T, TOP), 1 / TOP, device=dev), topk_ids=tk, router_logits=torch.zeros(T, E, device=dev))
x0 = torch.randn(T, H, device=dev, dtype=torch.bfloat16); x = x0.clone()
def moe(): x.copy_(x0); fused_moe(x, w1, w2, rp, moe_runner_config=mcfg, use_fp8_w8a8=True, w1_scale=s1, w2_scale=s2, block_shape=[128, 128])
P = Pacer(4); S = torch.cuda.Stream(dev); L = a.layers
with torch.cuda.stream(S):
    for _ in range(3): moe(); P.pace(S, 0)
torch.cuda.synchronize()
T2 = 512; x2 = x0[:T2].clone()
rp2 = StandardTopKOutput(topk_weights=rp.topk_weights[:T2].contiguous(), topk_ids=tk[:T2].contiguous(), router_logits=rp.router_logits[:T2].contiguous())
def moe2(): x2.copy_(x0[:T2]); fused_moe(x2, w1, w2, rp2, moe_runner_config=mcfg, use_fp8_w8a8=True, w1_scale=s1, w2_scale=s2, block_shape=[128, 128])
with torch.cuda.stream(S):
    for _ in range(3): moe2(); P.mark(S, 1); P.pace_rel(S, 1)
torch.cuda.synchronize()
def capture(mode, fn=moe):
    g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(S):
        with torch.cuda.graph(g, stream=S):
            for _ in range(L):
                if mode == "C": P.mark(S, 1)
                fn()
                if mode == "B": P.pace(S, 0)
                elif mode == "C": P.pace_rel(S, 1)
    torch.cuda.synchronize(); return g
GA, GB, GC = capture("A"), capture("B"), capture("C")
GA2, GC2 = capture("A", moe2), capture("C", moe2)
def treplay(g, s=None):
    s = s or S
    with torch.cuda.stream(s):
        e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True); e0.record(s); g.replay(); e1.record(s)
    e1.synchronize(); return e0.elapsed_time(e1)
def teager(with_pace):
    with torch.cuda.stream(S):
        e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True); e0.record(S)
        for _ in range(L):
            moe()
            if with_pace: P.pace(S, 0)
        e1.record(S)
    e1.synchronize(); return e0.elapsed_time(e1)
def m1(n):
    t = {"A": [], "B": [], "C": []}; G_ = {"A": GA, "B": GB, "C": GC}; rot = ["A", "B", "C"]
    for i in range(n):
        for k in rot[i % 3:] + rot[:i % 3]: t[k].append(treplay(G_[k]))
    return st.median(t["A"]), st.median(t["B"]), st.median(t["C"]), t
def m2(tcall_ns, duties, n):
    out = {}
    for d in duties:
        P.set_duty(0, d, tcall_ns); P.set_rel(1, d)
        tb = st.median([treplay(GB) for _ in range(n)]); tc = st.median([treplay(GC) for _ in range(n)])
        out[d] = dict(ns=P.get(0), f=P.get(1), B_ms=tb, duty_B=L * tcall_ns / 1e6 / tb, C_ms=tc, duty_C=L * tcall_ns / 1e6 / tc)
    P.set(0, 0); P.set(1, 0); return out
def m2small(duties, n):
    t0 = st.median([treplay(GA2) for _ in range(n)]); out = {"A_ms": t0}
    for d in duties:
        P.set_rel(1, d); tc = st.median([treplay(GC2) for _ in range(n)]); out[str(d)] = dict(C_ms=tc, duty_C=t0 / tc)
    P.set(1, 0); return out
GCS = {}
def m4(n):
    lib = os.environ.get("VP_GC_LIB")
    if not lib: return dict(skipped="no VP_GC_LIB")
    try:
        if not GCS:   # one split call: stream a = P92 (groups 5..15), stream b = P40 (groups 0..4)
            gc = ctypes.CDLL(lib); A_ = (ctypes.c_int * 11)(*range(5, 16)); B_ = (ctypes.c_int * 5)(*range(5))
            o = (ctypes.c_ulonglong * 2)(); nn = (ctypes.c_int * 2)()
            rc = gc.vp_gc_streams(A_, 11, B_, 5, o, nn)
            if rc != 0: return dict(rc=rc)
            GCS["P92"] = (torch.cuda.ExternalStream(stream_ptr=o[0], device=dev), int(nn[0]))
            GCS["P40"] = (torch.cuda.ExternalStream(stream_ptr=o[1], device=dev), int(nn[1]))
        res = {}
        for nm, (gs, sm) in GCS.items():
            ts = [treplay(GB, gs) for _ in range(n)]; res[nm] = dict(sm=sm, t_ms=st.median(ts))
        return res
    except Exception as ex:
        return dict(error=repr(ex))
t_start = time.time()
# ---- stage 1: smoke
ma, mb_, mc, _ = m1(3); tcall = ma / L * 1e6
d2 = m2(tcall, [0.55], 3); m3a, m3b = teager(False), teager(True); g4 = m4(2)
ok = (mb_ / ma - 1 < 0.05) and (mc / ma - 1 < 0.05) and abs(d2[0.55]["duty_B"] - 0.55) < 0.1 and abs(d2[0.55]["duty_C"] - 0.55) < 0.1   # M4 recorded, not gated
emit(dict(kind="smoke", A_ms=ma, B_ms=mb_, C_ms=mc, duty055=d2[0.55], eager=(m3a, m3b), gc=g4, ok=ok, layers=L))
if not ok: print("SMOKE FAIL -> exit 8", flush=True); sys.exit(8)
# ---- stage 2: measurement
ma, mb_, mc, tt = m1(45); tcall = ma / L * 1e6
ov = mb_ / ma - 1; ovc = mc / ma - 1; per_pace_us = (mb_ - ma) / L * 1e3
emit(dict(kind="M1", A_ms=ma, B_ms=mb_, C_ms=mc, overhead_B=ov, overhead_C=ovc, per_pace_us=per_pace_us, per_markpace_us=(mc - ma) / L * 1e3,
          sd={k: st.pstdev(v) for k, v in tt.items()}, n=len(tt["A"]), t_call_us=tcall / 1e3))
d2 = m2(tcall, [0.85, 0.70, 0.55, 0.40], 10); emit(dict(kind="M2", duty={str(k): v for k, v in d2.items()}))
emit(dict(kind="M2s", T=T2, res=m2small([0.85, 0.55, 0.40], 10)))
e = [(teager(False), teager(True)) for _ in range(12)]
emit(dict(kind="M3", eager_ms=st.median([x for x, _ in e]), eager_pace_ms=st.median([y for _, y in e]), overhead=st.median([y for _, y in e]) / st.median([x for x, _ in e]) - 1))
emit(dict(kind="M4", gc=m4(10), whole_ms=st.median([treplay(GB) for _ in range(10)])))
print(f"== summary: M1 overhead at inf B {ov * 100:+.3f}% C {ovc * 100:+.3f}% ({per_pace_us:.2f} us per pace, call {tcall / 1e3:.1f} us); M2 duty "
      + " ".join(f"{k}->B {v['duty_B']:.3f} C {v['duty_C']:.3f}" for k, v in d2.items()) + f"; total {time.time() - t_start:.0f} s", flush=True)
