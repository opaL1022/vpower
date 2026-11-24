"""x3_moegemv.py -- decode MoE up (x3_moegemv.cu moe_up) vs SGLang's tuned Triton fused_moe up on the x3_moe.py
problem (Qwen3-30B-A3B layer-3 routing, M 128 tokens, top-8, FP8 W8A8 block 128). 40 / 48 / 132 SM green contexts.
Correctness on the valid (non-padding) sorted rows: max |diff| / max |ref| and the 99.9th percentile of |diff| / |ref|.
usage: python x3_moegemv.py --out DIR   (env MG_LIB = path of x3_moegemv.so, MG_CFGS = "cfg:occ ...")"""
import os, sys, json, ctypes, statistics
here = os.path.dirname(os.path.abspath(__file__))
OUTD = sys.argv[sys.argv.index("--out") + 1]
sys.argv = ["x3_moe.py", "--out", OUTD]
_src = open(os.path.join(here, "x3_moe.py")).read()
exec(compile(_src[:_src.index("if a.ncu:")], "x3_moe.py", "exec"))
import torch
L = ctypes.CDLL(os.environ["MG_LIB"])
for fn_ in (L.moe_up, L.moe_up2, L.moe_up3):
    fn_.restype = ctypes.c_int; fn_.argtypes = [ctypes.c_ulonglong] * 8 + [ctypes.c_int] * 9 + [ctypes.c_int, ctypes.c_int, ctypes.c_ulonglong]
N = 2 * I
valid = (sorted_ids < M * TOP)
vrows = torch.nonzero(valid).flatten()
ref = run("up", BASE["up"]).float()[vrows]
def ours(cfg, grid, out):
    # cfg >= 100000 -> moe_up3 (cfg - 100000; +10000 no-compute), >= 10000 -> moe_up2, else moe_up
    if cfg >= 100000: f = L.moe_up3; cfg -= 100000
    elif cfg >= 10000: f = L.moe_up2; cfg %= 10000
    else: f = L.moe_up
    rc = f(a1.data_ptr(), a1s.data_ptr(), w1.data_ptr(), s1.data_ptr(), sorted_ids.data_ptr(), expert_ids.data_ptr(), ntp.data_ptr(),
                  out.data_ptr(), E, N, M * TOP, TOP, a1s.stride(0), a1s.stride(1), s1.stride(0), s1.stride(1), s1.stride(2),
                  cfg, grid, torch.cuda.current_stream().cuda_stream)
    if rc: raise RuntimeError(f"moe_up rc={rc}")
def tim(fn, nsm, reps=15):
    s = gc_stream(nsm); ts = []
    with torch.cuda.stream(s):
        fn(); fn(); torch.cuda.synchronize()
        for _ in range(reps):
            flush.zero_(); torch.cuda._sleep(3_000_000)
            e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
            e0.record(s); fn(); e1.record(s); torch.cuda.synchronize(); ts.append(e0.elapsed_time(e1) * 1e3)
    return statistics.median(ts), min(ts), max(ts)
def dump(r):
    print(json.dumps(r), flush=True)
    with open(os.path.join(OUTD, "moegemv.jsonl"), "a") as f: f.write(json.dumps(r) + "\n")
cfgs = [tuple(int(x) for x in c.split(":")) for c in os.environ.get("MG_CFGS", "42:2 43:1 44:1 82:1 24:2 26:2 28:2").split()]
print(f"valid rows {vrows.numel()} of {sorted_ids.numel()}, unique weight bytes {BYTES['up']/1e6:.1f} MB", flush=True)
for nsm in (40, 48, 132):
    C = torch.empty(TOT, N, device=dev, dtype=torch.bfloat16)
    us, lo, hi = tim(lambda: run("up", BASE["up"], C), nsm)
    dump(dict(kernel="triton_up", nsm=nsm, us=us, us_min=lo, us_max=hi, gbps_per_sm=BYTES["up"] / us / 1e3 / nsm, pct_hbm=BYTES["up"] / us / 1e3 / 4591 * 100))
    for cfg, occ in cfgs:
        C2 = torch.zeros(TOT, N, device=dev, dtype=torch.bfloat16)
        try:
            s = gc_stream(nsm)
            with torch.cuda.stream(s): ours(cfg, occ * nsm, C2); torch.cuda.synchronize()
            got = C2.float()[vrows]
            d = (got - ref).abs(); rel = d / ref.abs().clamp_min(1e-3 * ref.abs().max())
            us, lo, hi = tim(lambda: ours(cfg, occ * nsm, C2), nsm)
            dump(dict(kernel=f"gemv_{cfg}_occ{occ}", nsm=nsm, us=us, us_min=lo, us_max=hi, gbps_per_sm=BYTES["up"] / us / 1e3 / nsm,
                      pct_hbm=BYTES["up"] / us / 1e3 / 4591 * 100, max_rel=float(d.max() / ref.abs().max()),
                      rel_p999=float(torch.quantile(rel.flatten()[:4_000_000], 0.999)), nan=bool(torch.isnan(got).any())))
        except Exception as ex:
            dump(dict(kernel=f"gemv_{cfg}_occ{occ}", nsm=nsm, error=f"{type(ex).__name__}: {str(ex)[-300:]}"))
print("x3mg done", flush=True)
