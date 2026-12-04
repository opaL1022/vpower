"""mb_layer.py -- G3 microbench M5 (pd/MEASURE.md "G3 M5"; single GPU): layer pacing at eager breaks, the pyhook43 default.
A "layer" = one replay of a 1-call fused_moe graph (the graph piece) + an eager break; L layers per pass, as the breakable prefill.
  M5a duty accuracy (T = 2048 and 512): at each break the host launches k_pace_rel (slot 0) then k_mark when f > 0, nothing at f = 0
      (pass entry marks once). Duty = plain pass time / paced pass time.
  M5b overhead at infinity: plain loop vs loop with the host-side f check (no launch) vs "always launch" (pace_rel + mark at f = 0).
  M5c host run-ahead: host time to launch a pass vs GPU time; and switch lag: f set from 0 to duty 0.55 by the host when the GPU
      reaches layer L/2 (polled with an event) -> how many layers later the GPU actually slows (from per-layer events).
Output: --out DIR (m5.jsonl). Smoke checks first (exit 8)."""
import argparse, json, os, statistics as st, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pace import Pacer
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--layers", type=int, default=48); a = ap.parse_args()
os.makedirs(a.out, exist_ok=True); OUTF = open(os.path.join(a.out, "m5.jsonl"), "w")
def emit(d): OUTF.write(json.dumps(d) + "\n"); OUTF.flush(); print("res " + json.dumps(d), flush=True)
dev = torch.device("cuda", 0); torch.cuda.set_device(dev); gen = torch.Generator(device=dev); gen.manual_seed(5)
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
set_global_server_args_for_scheduler(ServerArgs(model_path=os.environ.get("X2_MODEL", "/work/<user>/models/Qwen3-30B-A3B-Instruct-2507-FP8")))
from sglang.srt.layers.moe.moe_runner import MoeRunnerConfig
from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import fused_moe
from sglang.srt.layers.moe.topk import StandardTopKOutput
E, H, I, TOP = 128, 2048, 768, 8
mcfg = MoeRunnerConfig(inplace=True)
w1 = (torch.randn(E, 2 * I, H, device=dev) * 0.05).to(torch.float8_e4m3fn); w2 = (torch.randn(E, H, I, device=dev) * 0.05).to(torch.float8_e4m3fn)
s1 = torch.rand(E, 2 * I // 128, H // 128, device=dev) * 0.01; s2 = torch.rand(E, H // 128, I // 128, device=dev) * 0.01
P = Pacer(4); S = torch.cuda.Stream(dev); L = a.layers
def piece(T):
    tk = torch.stack([torch.randperm(E, device=dev, generator=gen)[:TOP] for _ in range(T)]).to(torch.int32)
    rp = StandardTopKOutput(topk_weights=torch.full((T, TOP), 1 / TOP, device=dev), topk_ids=tk, router_logits=torch.zeros(T, E, device=dev))
    x0 = torch.randn(T, H, device=dev, dtype=torch.bfloat16); x = x0.clone()
    def moe(): x.copy_(x0); fused_moe(x, w1, w2, rp, moe_runner_config=mcfg, use_fp8_w8a8=True, w1_scale=s1, w2_scale=s2, block_shape=[128, 128])
    with torch.cuda.stream(S):
        for _ in range(3): moe()
    torch.cuda.synchronize(); g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(S):
        with torch.cuda.graph(g, stream=S): moe()
    torch.cuda.synchronize(); KEEP.append((x, x0, rp, tk)); return g   # inputs must outlive the graph (971830 freed them -> illegal access)
KEEP = []
G = {2048: piece(2048), 512: piece(512)}
def run_pass(g, mode, evs=None, switch=None):
    """mode: plain | check (host f check, launch only if f > 0) | always (pace_rel + mark every break)."""
    with torch.cuda.stream(S):
        e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True); e0.record(S)
        marked = False
        if mode == "check" and P.get(0) != 0: P.mark(S, 0); marked = True
        th0 = time.perf_counter()
        for i in range(L):
            g.replay()
            if switch is not None and i == L // 2: switch()
            if mode == "check":
                if P.get(0) != 0:
                    if marked: P.pace_rel(S, 0)
                    P.mark(S, 0); marked = True
            elif mode == "always":
                P.pace_rel(S, 0); P.mark(S, 0)
            if evs is not None:
                ev = torch.cuda.Event(enable_timing=True); ev.record(S); evs.append(ev)
        th = time.perf_counter() - th0
        e1.record(S)
    e1.synchronize(); return e0.elapsed_time(e1), th * 1e3
def duty(T, d, n):
    P.set(0, 0); t0 = st.median([run_pass(G[T], "check")[0] for _ in range(n)])
    P.set_rel(0, d); t1 = st.median([run_pass(G[T], "check")[0] for _ in range(n)]); P.set(0, 0)
    return dict(T=T, target=d, plain_ms=t0, paced_ms=t1, duty=t0 / t1)
for T in (2048, 512):
    for _ in range(2): run_pass(G[T], "check")
# smoke
sm = duty(2048, 0.55, 2)
ok = abs(sm["duty"] - 0.55) < 0.1
emit(dict(kind="smoke", **sm, ok=ok))
if not ok: print("SMOKE FAIL -> exit 8", flush=True); sys.exit(8)
# M5a
for T in (2048, 512):
    for d in (0.85, 0.70, 0.55, 0.40): emit(dict(kind="M5a", **duty(T, d, 8)))
# M5b (rotated order, f = 0)
P.set(0, 0); t = {"plain": [], "check": [], "always": []}; ks = list(t)
for i in range(30):
    for k in ks[i % 3:] + ks[:i % 3]: t[k].append(run_pass(G[2048], k)[0])
md = {k: st.median(v) for k, v in t.items()}
emit(dict(kind="M5b", T=2048, L=L, med_ms=md, sd={k: st.pstdev(v) for k, v in t.items()},
          overhead_check=md["check"] / md["plain"] - 1, overhead_always=md["always"] / md["plain"] - 1))
# M5c: host run-ahead and switch lag
P.set(0, 0); g = G[2048]; gpu, host = zip(*[run_pass(g, "check") for _ in range(5)])
res = dict(kind="M5c", gpu_ms=st.median(gpu), host_launch_ms=st.median(host))
lags = []
for rep in range(5):
    P.set(0, 0); evs = []; sw = {}
    def switch():
        P.set_rel(0, 0.55); sw["t"] = time.perf_counter()
    _, _ = run_pass(g, "check", evs, switch)
    dts = [evs[0].elapsed_time(evs[0])] + [evs[i - 1].elapsed_time(evs[i]) for i in range(1, L)]
    base = st.median(dts[1:L // 2]); slow = [i for i in range(L // 2, L) if dts[i] > base * 1.4]
    lags.append(dict(base_ms=base, first_slow_layer=(slow[0] if slow else None), switch_at_launch_of=L // 2))
P.set(0, 0); res["switch"] = lags; emit(res)
print("== M5 done", flush=True)
