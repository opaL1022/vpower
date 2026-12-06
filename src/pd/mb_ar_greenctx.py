"""P1 microbench (pd/MULTIGPU_PLAN.md): all-reduce on green-context SM partitions, TP2, SGLang 0.5.19's own communicators.

Run with 2 ranks:  python -m torch.distributed.run --nproc_per_node 2 mb_ar_greenctx.py <out.jsonl>
Communicators: sglang PyNcclCommunicator (NCCL kernels on the *current* stream, so on the green-ctx stream) and CustomAllreduce
(ops.all_reduce on the current stream). torch.distributed NCCL is NOT used for timing (it runs on its own internal stream and
would ignore the partition). Two of each (P and D), like pdmux's duplicated prefill TP group.
Partitions: sgl_kernel.spatial.create_greenctx_stream_by_value(a, b) -> (stream with a SMs, stream with b SMs).
Timing: a ~30 ms spin kernel first on each stream (all ops queued before the GPU reaches them), then one CUDA event pair per
operation on the stream it runs on; p50 / p90 over N ops; each rank measures, the record keeps
the max over ranks of each statistic. A watchdog exits the process if one configuration hangs (pre-registered hang check).
Parts:
  i   : latency vs partition SMs, message sizes D (bs x 2048 x 2 B) and P (chunk x 2048 x 2 B), pynccl and CA (<= CA max)
  ii  : P big messages (comm_P on the P partition) concurrent with D small messages (comm_D on the D partition)
  iii : bf16 GEMM filling the P partition concurrent with D small all-reduces
"""
import json, os, sys, threading, time, statistics as st
import torch, torch.distributed as dist

HID = 2048
N_OPS = int(os.environ.get("MB_N", "200"))
OUT = sys.argv[1]


def main():
    dist.init_process_group("gloo")
    rank = dist.get_rank(); ws = dist.get_world_size()
    torch.cuda.set_device(rank); dev = torch.device("cuda", rank)
    from sglang.srt.distributed.device_communicators.pynccl import PyNcclCommunicator
    from sglang.srt.distributed.device_communicators.custom_all_reduce import CustomAllreduce
    from sgl_kernel import spatial
    gP = dist.new_group(backend="gloo"); gD = dist.new_group(backend="gloo")
    ncP = PyNcclCommunicator(gP, dev); ncD = PyNcclCommunicator(gD, dev)
    ncP.disabled = False; ncD.disabled = False   # sglang leaves pynccl disabled after init (GroupCoordinator / pdmux enable it)
    try:   # CustomAllreduce's p2p check needs sglang's world group
        from sglang.srt.distributed.parallel_state import init_distributed_environment
        init_distributed_environment(world_size=ws, rank=rank, local_rank=rank, backend="gloo")
        caP = CustomAllreduce(gP, dev); caD = CustomAllreduce(gD, dev)
    except Exception as e:
        print(f"[rank {rank}] CustomAllreduce unavailable ({e!r}); pynccl only", flush=True)
        class _Off: disabled = True; max_size = 0
        caP = caD = _Off()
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
                    out.write(json.dumps(dict(part="hang", cfg=prog["cfg"])) + "\n"); out.flush()
                os._exit(3)
    threading.Thread(target=watchdog, daemon=True).start()

    def emit(rec):
        recs = [None] * ws; dist.all_gather_object(recs, rec)
        if out:
            m = dict(recs[0])
            for k, v in recs[0].items():
                if isinstance(v, float):
                    m[k] = max(r[k] for r in recs)
            out.write(json.dumps(m) + "\n"); out.flush()
            print(json.dumps(m), flush=True)
        prog["t"] = time.time()

    def ar(backend, comm_nc, comm_ca, x):
        if backend == "ca":
            return comm_ca.custom_all_reduce(x)
        comm_nc.all_reduce(x); return x

    SLEEP = int(float(os.environ.get("MB_SLEEP_CYC", "6e7")))   # ~30 ms at 1.98 GHz: the GPU waits while Python enqueues all ops

    def timed(stream, fn, n):
        # a spin kernel first, so every op is already queued when the GPU reaches it: the event pair then measures GPU execution,
        # not the Python launch gap (976897: small messages floored at ~25 us = launch bound without this)
        ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(n)]
        with torch.cuda.stream(stream):
            torch.cuda._sleep(SLEEP)
            for a, b in ev:
                a.record(); fn(); b.record()
        return ev

    def stats(ev):
        torch.cuda.synchronize()
        v = sorted(a.elapsed_time(b) * 1e3 for a, b in ev)   # us
        return dict(p50=v[len(v) // 2], p90=v[int(0.9 * len(v))], mean=st.mean(v))

    def stream_for(sm):
        if sm >= tot:
            return torch.cuda.Stream(dev), "normal"
        a, _ = spatial.create_greenctx_stream_by_value(sm, max(8, (tot - sm) // 8 * 8), rank)
        return a, f"gc{sm}"

    caD_max = caD.max_size
    print(f"[rank {rank}] SMs {tot}, CA max {caD_max} B, CA disabled {caD.disabled}, full_nvlink {getattr(caD, 'full_nvlink', None)}", flush=True)
    sizes_d = [bs * HID * 2 for bs in (1, 8, 32, 64, 128, 256)]
    sizes_p = [c * HID * 2 for c in (2048, 4096, 8192)]
    # ---- part i
    for sm in (8, 16, 32, 64, 120, tot):
        s, tag = stream_for(sm)
        for nb in sizes_d + sizes_p:
            x = torch.ones(nb // 2, dtype=torch.bfloat16, device=dev)
            for be in ("nccl", "ca"):
                if be == "ca" and (caD.disabled or nb > caD_max):
                    continue
                prog["cfg"] = f"i {tag} {nb} {be}"; dist.barrier()
                n = N_OPS if nb <= 1 << 20 else 50
                timed(s, lambda: ar(be, ncD, caD, x), 10); torch.cuda.synchronize()
                r = stats(timed(s, lambda: ar(be, ncD, caD, x), n))
                emit(dict(part="i", stream=tag, sm=float(sm) if sm < tot else float(tot), bytes=nb, backend=be, **r))
    # ---- part ii / iii
    xP = torch.ones(4096 * HID, dtype=torch.bfloat16, device=dev)
    xD = torch.ones(64 * HID, dtype=torch.bfloat16, device=dev)
    A = torch.randn(8192, 8192, dtype=torch.bfloat16, device=dev); B = torch.randn(8192, 8192, dtype=torch.bfloat16, device=dev)
    for dsm in (16, 32, 64):
        psm = (tot - dsm) // 8 * 8
        sP, sD = spatial.create_greenctx_stream_by_value(psm, dsm, rank)
        for be in ("nccl", "ca"):
            if be == "ca" and caD.disabled:
                continue
            # D alone on its partition
            prog["cfg"] = f"ii alone d{dsm} {be}"; dist.barrier()
            timed(sD, lambda: ar(be, ncD, caD, xD), 10); torch.cuda.synchronize()
            alone = stats(timed(sD, lambda: ar(be, ncD, caD, xD), N_OPS))
            # P alone (bandwidth reference)
            prog["cfg"] = f"ii Palone p{psm}"; dist.barrier()
            pa = stats(timed(sP, lambda: ar("nccl", ncP, caP, xP), 50))
            # concurrent: P big stream of all-reduces + D small
            prog["cfg"] = f"ii conc p{psm} d{dsm} {be}"; dist.barrier()
            evP = timed(sP, lambda: ar("nccl", ncP, caP, xP), 120)
            evD = timed(sD, lambda: ar(be, ncD, caD, xD), N_OPS)
            conc = stats(evD); pc = stats(evP)
            emit(dict(part="ii", psm=float(psm), dsm=float(dsm), backend=be, d_alone_p50=alone["p50"], d_alone_p90=alone["p90"],
                      d_conc_p50=conc["p50"], d_conc_p90=conc["p90"], p_alone_p50=pa["p50"], p_conc_p50=pc["p50"]))
            # iii: GEMM filling the P partition + D small all-reduces
            prog["cfg"] = f"iii gemm p{psm} d{dsm} {be}"; dist.barrier()
            evG = timed(sP, lambda: torch.mm(A, B), 30)
            evD = timed(sD, lambda: ar(be, ncD, caD, xD), N_OPS)
            g = stats(evG); conc3 = stats(evD)
            emit(dict(part="iii", psm=float(psm), dsm=float(dsm), backend=be, d_alone_p50=alone["p50"], d_gemm_p50=conc3["p50"],
                      d_gemm_p90=conc3["p90"], gemm_ms=g["p50"] / 1e3))
    prog["cfg"] = "done"; dist.barrier()
    if out:
        out.write(json.dumps(dict(part="done")) + "\n")


if __name__ == "__main__":
    main()
