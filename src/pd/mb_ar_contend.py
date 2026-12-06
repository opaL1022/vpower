"""P1b microbench (pd/MULTIGPU_PLAN.md, 12-06 coordinator item 2): where does the D all-reduce slowdown under P traffic come from?

976899 found: D all-reduce (256 KB) on the D partition gets +8..11 us while the P partition runs 16 MB all-reduces, independent of
the D partition's SM count (16/32/64). This script only measures (no tuning):
  iv  : D bs in {1, 8, 64} (4 KB / 32 KB / 256 KB), D backend CA and pynccl, D partition 32 and 64 SM, against P interferers:
          none       - D alone
          nccl16M    - P pynccl all-reduce 16 MB (the 976899 case)      -> NVLink/NVSwitch + SMs
          nccl8M     - P pynccl all-reduce 8 MB                          -> same size as the CA case
          ca8M       - P CustomAllreduce 8 MB                            -> NVLink via IPC peer loads/stores, no NCCL
          hbm_sm     - P elementwise x.mul_(1.0) on 256 MB               -> HBM + SMs, no NVLink
          ce_local   - P same-device memcpy 256 MB (cudaMemcpyAsync)     -> copy engine + HBM, no SMs, no NVLink
          gemm       - P bf16 GEMM 8192^2                                -> SMs + L2/HBM + power
  v   : D partition fixed at 32 SM, P partition SM count in {32, 64, 96}, P = nccl16M, D = CA and pynccl, bs 64
        (does the increment track P's achieved bandwidth?)
The job script also re-runs part iv's nccl16M row under NCCL_MIN/MAX_NCHANNELS = 4 and 16 (env read at communicator init;
use only the D=CA rows there: D=pynccl is changed by the same env).
Timing as mb_ar_greenctx.py: a ~30 ms spin kernel on each stream first, CUDA event per op, p50/p90, max over the 2 ranks.
Each record also has P's achieved rate (GB/s of message bytes for all-reduce, of bytes moved for hbm/ce) and the span of the P
and D runs (P must cover D; flagged p_covers_d).
Run: python -m torch.distributed.run --nproc_per_node 2 mb_ar_contend.py <out.jsonl>   (env MB_PARTS=iv,v)
"""
import json, os, sys, threading, time, statistics as st
import torch, torch.distributed as dist

HID = 2048
N_D = int(os.environ.get("MB_N", "200"))
OUT = sys.argv[1]
PARTS = os.environ.get("MB_PARTS", "iv,v").split(",")
NCH = os.environ.get("NCCL_MAX_NCHANNELS", "default")


def main():
    dist.init_process_group("gloo")
    rank = dist.get_rank(); ws = dist.get_world_size()
    torch.cuda.set_device(rank); dev = torch.device("cuda", rank)
    from sglang.srt.distributed.device_communicators.pynccl import PyNcclCommunicator
    from sglang.srt.distributed.device_communicators.custom_all_reduce import CustomAllreduce
    from sglang.srt.distributed.parallel_state import init_distributed_environment
    from sgl_kernel import spatial
    gP = dist.new_group(backend="gloo"); gD = dist.new_group(backend="gloo")
    ncP = PyNcclCommunicator(gP, dev); ncD = PyNcclCommunicator(gD, dev)
    ncP.disabled = False; ncD.disabled = False
    init_distributed_environment(world_size=ws, rank=rank, local_rank=rank, backend="gloo")
    caP = CustomAllreduce(gP, dev); caD = CustomAllreduce(gD, dev)
    tot = spatial.get_sm_available(rank)
    out = open(OUT, "a") if rank == 0 else None
    prog = {"t": time.time(), "cfg": "init"}

    def watchdog():
        lim = float(os.environ.get("MB_HANG_S", "60"))
        while True:
            time.sleep(5)
            if time.time() - prog["t"] > lim:
                print(f"[rank {rank}] HANG > {lim:.0f} s in {prog['cfg']}", file=sys.stderr, flush=True)
                if out:
                    out.write(json.dumps(dict(part="hang", cfg=prog["cfg"], nch=NCH)) + "\n"); out.flush()
                os._exit(3)
    threading.Thread(target=watchdog, daemon=True).start()

    def emit(rec):
        recs = [None] * ws; dist.all_gather_object(recs, rec)
        if out:
            m = dict(recs[0])
            for k, v in recs[0].items():
                if isinstance(v, float):
                    m[k] = max(r[k] for r in recs)
            m["p_covers_d"] = all(r.get("p_covers_d", True) for r in recs)
            out.write(json.dumps(m) + "\n"); out.flush()
            print(json.dumps(m), flush=True)
        prog["t"] = time.time()

    SLEEP = int(float(os.environ.get("MB_SLEEP_CYC", "6e7")))

    def timed(stream, fn, n):
        ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(n)]
        with torch.cuda.stream(stream):
            torch.cuda._sleep(SLEEP)
            for a, b in ev:
                a.record(); fn(); b.record()
        return ev

    GATE = int(float(os.environ.get("MB_GATE_CYC", "3e8")))   # ~150 ms: longer than enqueueing P and D

    def gated(stream, gate, fn, n):
        ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(n)]
        with torch.cuda.stream(stream):
            stream.wait_event(gate)
            for a, b in ev:
                a.record(); fn(); b.record()
        return ev

    def stats(ev):
        torch.cuda.synchronize()
        v = sorted(a.elapsed_time(b) * 1e3 for a, b in ev)
        return dict(p50=v[len(v) // 2], p90=v[int(0.9 * len(v))], mean=st.mean(v))

    def ar_d(be, x):
        if be == "ca":
            return caD.custom_all_reduce(x)
        ncD.all_reduce(x); return x

    xP16 = torch.ones(4096 * HID, dtype=torch.bfloat16, device=dev)
    xP8 = torch.ones(2048 * HID, dtype=torch.bfloat16, device=dev)
    big = torch.ones(128 << 20, dtype=torch.bfloat16, device=dev)     # 256 MB
    big2 = torch.empty_like(big)
    A = torch.randn(8192, 8192, dtype=torch.bfloat16, device=dev); B = torch.randn(8192, 8192, dtype=torch.bfloat16, device=dev)
    # interferer: (fn, count, bytes counted per op for the achieved rate). Counts x MB_PMULT (default 3): 976911 with x1 left 14 rows
    # where P did not cover D (P's ops are enqueued first, so D starts several ms later; P must last past D's end).
    PM = int(os.environ.get("MB_PMULT", "3"))
    P = {
        "nccl16M": (lambda: ncP.all_reduce(xP16), 120, xP16.numel() * 2),
        "nccl8M": (lambda: ncP.all_reduce(xP8), 200, xP8.numel() * 2),
        "ca8M": (lambda: caP.custom_all_reduce(xP8), 200, xP8.numel() * 2),
        "hbm_sm": (lambda: big.mul_(1.0), 60, big.numel() * 2 * 2),
        "ce_local": (lambda: big2.copy_(big), 40, big.numel() * 2 * 2),
        "gemm": (lambda: torch.mm(A, B), 30, 0),
    }

    def run(part, psm, dsm, be, bs, pname, extra=None):
        sP, sD = spatial.create_greenctx_stream_by_value(psm, dsm, rank)
        xD = torch.ones(bs * HID, dtype=torch.bfloat16, device=dev)
        prog["cfg"] = f"{part} p{psm} d{dsm} {be} bs{bs} {pname} nch{NCH}"; dist.barrier()
        timed(sD, lambda: ar_d(be, xD), 10); torch.cuda.synchronize()
        rec = dict(part=part, nch=NCH, psm=float(psm), dsm=float(dsm), backend=be, bs=bs, p=pname)
        if pname == "none":
            r = stats(timed(sD, lambda: ar_d(be, xD), N_D))
            rec.update(d_p50=r["p50"], d_p90=r["p90"])
        else:
            fn, n, nb = P[pname]; n *= PM
            # one gate for both streams: a spin on a third stream, P and D wait for its event, so both start together once
            # everything is enqueued (976913: a spin per stream left D starting after P had finished whenever enqueueing
            # P took longer than the spin)
            gs = torch.cuda.Stream(dev); gate = torch.cuda.Event()
            with torch.cuda.stream(gs):
                torch.cuda._sleep(GATE); gate.record()
            evP = gated(sP, gate, fn, n)
            evD = gated(sD, gate, lambda: ar_d(be, xD), N_D)
            torch.cuda.synchronize()
            # span of each run on the GPU, and whether P's ops cover D's
            p_span = evP[0][0].elapsed_time(evP[-1][1]); d_span = evD[0][0].elapsed_time(evD[-1][1])
            covers = evP[0][0].elapsed_time(evD[0][0]) >= 0 and evD[-1][1].elapsed_time(evP[-1][1]) >= 0
            r = stats(evD); rp = stats(evP)
            rec.update(d_p50=r["p50"], d_p90=r["p90"], p_op_p50_us=rp["p50"],
                       p_rate_GBs=(nb / (rp["p50"] * 1e-6) / 1e9) if nb else 0.0,
                       p_span_ms=p_span, d_span_ms=d_span, p_covers_d=bool(covers))
        if extra:
            rec.update(extra)
        emit(rec)

    print(f"[rank {rank}] SMs {tot}, CA max {caD.max_size}, NCCL_MAX_NCHANNELS={NCH}", flush=True)
    if "iv" in PARTS:
        pnames = ["none"] + list(P) if NCH == "default" else ["none", "nccl16M"]
        for dsm in ((32, 64) if NCH == "default" else (32,)):
            psm = (tot - dsm) // 8 * 8
            for bs in (1, 8, 64):
                for be in ("ca", "nccl"):
                    for pn in pnames:
                        run("iv", psm, dsm, be, bs, pn)
    if "v" in PARTS and NCH == "default":
        for psm in (32, 64, 96):
            for be in ("ca", "nccl"):
                run("v", psm, 32, be, 64, "none")
                run("v", psm, 32, be, 64, "nccl16M")
    prog["cfg"] = "done"; dist.barrier()
    if out:
        out.write(json.dumps(dict(part="done", nch=NCH)) + "\n")


if __name__ == "__main__":
    main()
