"""x3_graphpd.py -- X3 (cont.) item 3: decode 48 SM / prefill 84 SM complementarity with the CPU taken out.
Same per-phase layer as x3_phase.py (its setup code is executed from that file up to the "--ncu" branch: decode
bs=128 ctx 1536, prefill chunk 2048; qkv/o bf16 matmul, FA3, fused_moe). Here every arm replays a CUDA graph that
was captured ON THE PARTITION'S OWN green-context stream, with its own graph memory pool (no SGLang graph runner,
no shared buffers between the two phases: separate inputs, separate pools, weights read-only).
  decode graph  = DEC_L decode layers, prefill graph = PRE_L prefill layers (each replay = one launch).
  The CPU keeps <= 3 replays queued per stream; per-replay GPU time comes from events around each replay, and the
  gap between consecutive replays on a stream is reported (queue-ahead check: ~0 means the GPU never waited for CPU).
Arms (each SECS s, nvidia-smi power/SM clock every 100 ms):
  dec48, pre84, dec48+pre84, dec132, pre132,
  burn84 alone, dec48+burn84, burn48 alone, pre84+burn48  (burn = register-only tensor-core MMA loop, x3_burn.so:
  draws power, no memory traffic -> isolates the power-cap part of the slowdown from HBM/L2 interference)
"""
import ctypes, os, statistics, subprocess, sys, threading, time
here = os.path.dirname(os.path.abspath(__file__))
_src = open(os.path.join(here, "x3_phase.py")).read()
exec(compile(_src[:_src.index('if "--ncu" in sys.argv:')], "x3_phase.py", "exec"))   # defines parts, streams, sampler

def sampler(stop, rows):  # same as x3_phase.py's (defined after its "--ncu" branch, so not part of the exec'd prefix)
    p = subprocess.Popen(["nvidia-smi", "-i", os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0], "--query-gpu=power.draw,clocks.sm,clocks_event_reasons.active",
                          "--format=csv,noheader,nounits", "-lms", "100"], stdout=subprocess.PIPE, text=True)
    for line in p.stdout:
        rows.append((time.time(), line.strip()))
        if stop.is_set(): break
    p.terminate()

burn = ctypes.CDLL(os.environ.get("VP_BURN_LIB", os.path.join(here, "x3_burn.so")))
burn_out = torch.zeros(4096, device=dev)
BURN_ITERS = int(os.environ.get("X3G_BURN_ITERS", "200000"))
def burner(nsm):
    return [("burn", lambda: burn.vp_burn(ctypes.c_ulonglong(torch.cuda.current_stream().cuda_stream), nsm * 8, BURN_ITERS,
                                           ctypes.c_ulonglong(burn_out.data_ptr())))]
stream_buf = torch.empty(2 << 30, dtype=torch.uint8, device=dev).fill_(1)
def streamer(nsm):
    return [("stream", lambda: burn.vp_stream(ctypes.c_ulonglong(torch.cuda.current_stream().cuda_stream), nsm,
                                               ctypes.c_ulonglong(stream_buf.data_ptr()), ctypes.c_ulonglong(stream_buf.numel()),
                                               ctypes.c_ulonglong(burn_out.data_ptr())))]
DEC_L, PRE_L = int(os.environ.get("X3G_DEC_L", "20")), int(os.environ.get("X3G_PRE_L", "10"))
# A4 (2026-12-01): X3G_MOE_ONLY=1 -> each phase's "layer" is only its fused_moe (A4 shares MoE weight tiles), and a
# "mix132" graph = ONE fused_moe over the prefill rows + decode rows (weights read once: the mixed-batch upper bound M).
if os.environ.get("X3G_MOE_ONLY") == "1":
    dec_parts = [("moe", moe_dec)]; pre_parts = [("moe", moe_pre)]
xm0 = torch.cat([xp0, xd0]); xm = xm0.clone()
rm = StandardTopKOutput(topk_weights=torch.full((xm0.shape[0], TOP), 1 / TOP, device=dev), topk_ids=torch.cat([tkp, tkd]).contiguous(),
                        router_logits=torch.zeros(xm0.shape[0], E, device=dev))
def moe_mix():
    xm.copy_(xm0)
    fused_moe(xm, w1, w2, rm, moe_runner_config=cfg, use_fp8_w8a8=True, w1_scale=s1, w2_scale=s2, block_shape=[128, 128])
mix_parts = [("moe", moe_mix)] if os.environ.get("X3G_MOE_ONLY") == "1" else \
    [("qkv", lambda: torch.cat([ap, ad]) @ Wqkv), ("attn", fa3_pre), ("attn_d", fa3_dec), ("o", lambda: torch.cat([bp, bd]) @ Wo), ("moe", moe_mix)]
_ud, _up = set(tkd.flatten().tolist()), set(tkp.flatten().tolist())
print(f"experts: decode {len(_ud)}, prefill {len(_up)}, union {len(_ud | _up)} -> expert loads S {len(_ud) + len(_up)} vs M {len(_ud | _up)}", flush=True)

def capture(parts, n, s):
    with torch.cuda.stream(s):
        for _ in range(2): layer(parts)          # JIT / autotune / descriptor caches outside the capture
        torch.cuda.synchronize()
        gph = torch.cuda.CUDAGraph(); pool = torch.cuda.graph_pool_handle()
        with torch.cuda.graph(gph, pool=pool, stream=s):
            for _ in range(n): layer(parts)
        torch.cuda.synchronize()
        gph.replay(); torch.cuda.synchronize()
    return gph

G = {}
_need = os.environ.get("X3G_ARMS", "")
_want = set(x for a_ in _need.split(";") if a_ for x in a_.split(":")[1].split("+")) if _need else None
def want(n): return _want is None or n in _want
if want("dec48"): G["dec48"] = (capture(dec_parts, DEC_L, S_DEC), S_DEC, DEC_L)
if want("pre84"): G["pre84"] = (capture(pre_parts, PRE_L, S_PRE), S_PRE, PRE_L)
S_FULL2 = torch.cuda.Stream()
if want("dec132"): G["dec132"] = (capture(dec_parts, DEC_L, S_FULL), S_FULL, DEC_L)
if want("pre132"): G["pre132"] = (capture(pre_parts, PRE_L, S_FULL2), S_FULL2, PRE_L)
S_FULL3 = torch.cuda.Stream()
if want("mix132"): G["mix132"] = (capture(mix_parts, PRE_L, S_FULL3), S_FULL3, PRE_L)
if want("burn84"): G["burn84"] = (capture(burner(N_PRE), 1, S_PRE), S_PRE, 1)
if want("burn48"): G["burn48"] = (capture(burner(N_DEC), 1, S_DEC), S_DEC, 1)
# software rate limit for prefill: a fixed GPU-side sleep after every prefill layer (same SMs; the sleep kernel holds
# one CTA while it spins, so the partition is otherwise idle between layers) -> "preslp<us>" graphs
for us in [int(x) for x in os.environ.get("X3G_PRE_SLEEP_US", "").split(",") if x]:
    if want(f"preslp{us}"):
        cyc = int(us * 1.98e3)
        parts_s = pre_parts + [("sleep", lambda c=cyc: torch.cuda._sleep(c))]
        G[f"preslp{us}"] = (capture(parts_s, PRE_L, S_PRE), S_PRE, PRE_L)
if want("stream84"): G["stream84"] = (capture(streamer(N_PRE), 4, S_PRE), S_PRE, 4)
if want("stream48"): G["stream48"] = (capture(streamer(N_DEC), 4, S_DEC), S_DEC, 4)
print(f"captured graphs {sorted(G)}: decode {DEC_L} layers, prefill {PRE_L} layers (partitions {N_DEC}/{N_PRE} SM)", flush=True)

SECS = float(os.environ.get("X3P_SECS", "12"))
def arm(label, names):
    jobs = [G[n] for n in names]
    stop = threading.Event(); rows = []
    th = threading.Thread(target=sampler, args=(stop, rows), daemon=True); th.start(); time.sleep(0.5)
    ev = [[] for _ in jobs]; t0 = time.time()
    while time.time() - t0 < SECS:
        busy = True
        for i, (gph, s, nl) in enumerate(jobs):
            pend = sum(1 for (_, b) in ev[i][-4:] if not b.query())
            if pend < 3:
                a_ = torch.cuda.Event(enable_timing=True); b_ = torch.cuda.Event(enable_timing=True)
                with torch.cuda.stream(s):             # CUDAGraph.replay() launches on the CURRENT stream
                    a_.record(s); gph.replay(); b_.record(s)
                ev[i].append((a_, b_)); busy = False
        if busy: time.sleep(0.0002)
    t1 = time.time(); torch.cuda.synchronize(); stop.set(); th.join(timeout=3)
    w = [r for (t, r) in rows if t0 + 1 <= t <= t1]
    pw = [float(r.split(",")[0]) for r in w if r]; ck = [float(r.split(",")[1]) for r in w if r]
    rs = sorted({r.split(",")[2].strip() for r in w if r})
    out = []
    for (gph, s, nl), e in zip(jobs, ev):
        e = e[2:]
        per = statistics.median([x.elapsed_time(y) for x, y in e]) / nl
        gap = statistics.median([e[k][1].elapsed_time(e[k + 1][0]) for k in range(len(e) - 1)]) if len(e) > 2 else float("nan")
        span = e[0][0].elapsed_time(e[-1][1]) / (len(e) * nl)   # wall span per layer on this stream (>= per)
        out.append((per, gap, len(e), span))
    names_s = "+".join(names)
    print(f"arm,{label},{names_s}," + ",".join(f"{n}_layer_ms={p:.4f},{n}_span_ms={sp:.4f},{n}_gap_ms={gp:.4f},{n}_replays={k}" for n, (p, gp, k, sp) in zip(names, out))
          + f",power_W_mean={statistics.mean(pw):.0f},power_W_max={max(pw):.0f},sm_MHz_median={statistics.median(ck):.0f},"
          f"sm_MHz_min={min(ck):.0f},samples={len(pw)},reasons={'|'.join(rs)}", flush=True)

if _need:
    for a_ in _need.split(";"):
        if a_: lab, nm = a_.split(":"); arm(lab, nm.split("+"))
    print("x3g done", flush=True); sys.exit(0)
for label, names in (("dec48", ["dec48"]), ("pre84", ["pre84"]), ("both", ["dec48", "pre84"]),
                     ("dec132", ["dec132"]), ("pre132", ["pre132"]),
                     ("burn84", ["burn84"]), ("dec48+burn84", ["dec48", "burn84"]),
                     ("burn48", ["burn48"]), ("pre84+burn48", ["pre84", "burn48"]),
                     ("stream84", ["stream84"]), ("dec48+stream84", ["dec48", "stream84"]),
                     ("stream48", ["stream48"]), ("pre84+stream48", ["pre84", "stream48"]),
                     ("dec48_again", ["dec48"]), ("both_again", ["dec48", "pre84"])):
    arm(label, names)
print("x3g done", flush=True)
