#!/usr/bin/env python3
"""p_ar_bench.py -- 2-GPU all-reduce latency of the prefill (P) group's paths, for the D-CA-cap / NCCL CTA bound choice
(pd/MULTIGPU_P2_DESIGN.md section 50). No torchrun: mp.spawn, 2 processes, GPUs 0 and 1 of CUDA_VISIBLE_DEVICES.

usage:  [NCCL_CGA_CLUSTER_SIZE=1] [NCCL_MAX_CTAS=<b>] python3 p_ar_bench.py <tag> <path> [out.jsonl]
  path = ca    SGLang CustomAllReduceV2 built exactly as GroupCoordinator builds it (group = gloo cpu group, default sizes) = what P
               uses today; sizes the CA would refuse (should_custom_ar False: > 16 MiB) are timed on the path P takes instead
               (eager: torch.distributed NCCL, graph: pynccl) and labelled "nccl_fallback".
               PARB_CA_MAXBLK=<n> passes max_push_blocks / max_pull_blocks = n (the D cap, informational: what the cap costs).
         nccl  eager: torch.distributed.all_reduce on the NCCL device group (P's eager path, _all_reduce_in_place with pynccl
               disabled); graph: SGLang PyNcclCommunicator inside change_state(enable=True) (P's captured path).
  NCCL env (NCCL_CGA_CLUSTER_SIZE, NCCL_MAX_CTAS) is read once per process at communicator init: one launch per config.
Sizes: tokens x 2048 hidden x bf16, tokens from PARB_TOKENS (default "256 512 1024 2048 4096 8192 16384").
Per size and mode: 20 warm-up, then eager: 200 ops timed one by one between CUDA events recorded back to back (median, p10,
p90 over 200); graph: one CUDA graph of 10 chained ops, 40 timed replays (median of replay/10 over 40 replays = 400 ops).
Correctness: rank r contributes (r + 1) -> 3 after one eager all-reduce; the graph's chained output after its first replay
must be 3 * 2^(10-1) = 1536 (exact in bf16). Later replays overflow to inf (NCCL in place); timing does not depend on values.
Kernel grid (final pass, after all timing): both ranks run 3 eager ops per size, rank 0 records them with torch.profiler and reports the grid / block of every kernel whose name contains
"all_reduce", "AllReduce" or "nccl" (this is the check that NCCL_MAX_CTAS bounds the NCCL launch grid).
One JSON line per (path, mode, tokens) from rank 0 to stdout and to out.jsonl (if given).
"""
import json
import os
import socket
import statistics
import sys
import tempfile

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

HIDDEN = 2048
TOKENS = [int(t) for t in os.environ.get("PARB_TOKENS", "256 512 1024 2048 4096 8192 16384").split()]
N_EAGER = 200
G_OPS, G_REPS = 10, 40
WARM = 20
ENV_KEYS = ("NCCL_CGA_CLUSTER_SIZE", "NCCL_MAX_CTAS", "NCCL_MAX_NCHANNELS", "NCCL_NVLS_ENABLE", "NCCL_CUMEM_ENABLE",
            "PARB_CA_MAXBLK", "SGLANG_CUSTOM_ALL_REDUCE_V2_MAX_SIZE_KB")


def _q(xs, f):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, max(0, int(round(f * (len(xs) - 1)))))]


def _grids(fn, tmpdir, rank):
    """both ranks run fn 3 times (collective); rank 0 profiles them: kernel name -> grid / block of collective kernels"""
    if rank != 0:
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        return {}
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
    path = os.path.join(tmpdir, "trace.json")
    prof.export_chrome_trace(path)
    out = {}
    try:
        tr = json.load(open(path))
        for e in tr.get("traceEvents", []):
            if e.get("cat") != "kernel":
                continue
            nm = e.get("name", "")
            if any(s in nm for s in ("all_reduce", "AllReduce", "nccl", "memcpy_kernel")):
                a = e.get("args", {})
                out[nm[:90]] = {"grid": a.get("grid"), "block": a.get("block"), "regs": a.get("registers per thread")}
    except Exception as ex:
        out["error"] = repr(ex)
    finally:
        try:
            os.remove(path)
        except OSError:
            pass
    return out


def work(rank, world, tag, path, outp, port, tmpdir):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    dist.init_process_group("nccl", rank=rank, world_size=world, device_id=dev)
    cpu = dist.new_group(backend="gloo")
    ca = pyn = None
    caps = {}
    if path == "ca":
        # CA v2's NVLink check reads SGLang's world group (989992: "world group is not initialized"); torch.distributed is
        # already up, so init_distributed_environment only builds the world GroupCoordinator
        from sglang.srt.distributed import parallel_state as ps
        if getattr(ps, "_WORLD", None) is None:
            ps.init_distributed_environment(world_size=world, rank=rank, local_rank=rank, backend="nccl")
        from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import CustomAllReduceV2
        kw = {}
        mb = os.environ.get("PARB_CA_MAXBLK", "").strip()
        if mb:
            kw = {"max_push_blocks": int(mb), "max_pull_blocks": int(mb)}
        ca = CustomAllReduceV2(group=cpu, device=dev, **kw)
        if ca.disabled:
            raise SystemExit("CustomAllReduceV2 disabled on this pair (NVLink check failed?)")
        caps = {"push_blocks": int(ca._push_counter.shape[0]), "pull_blocks": int(ca.config.num_pull_blocks),
                "mc_blocks": ca.config.num_mc_blocks, "max_size": int(ca.max_size)}
    from sglang.srt.distributed.device_communicators.pynccl import PyNcclCommunicator
    pyn = PyNcclCommunicator(group=cpu, device=dev)
    envd = {k: os.environ.get(k) for k in ENV_KEYS if os.environ.get(k) is not None}

    def one(x, mode):
        """one all-reduce of x on the path P would take; returns (result, label)"""
        if ca is not None and ca.should_custom_ar(x):
            return ca.custom_all_reduce(x), "ca"
        lab = "nccl" if path == "nccl" else "nccl_fallback"
        if mode == "graph":
            with pyn.change_state(enable=True):
                pyn.all_reduce(x)
            return x, lab + "(pynccl)"
        dist.all_reduce(x)
        return x, lab + "(torch)"

    for n in TOKENS:
        numel = n * HIDDEN
        base = torch.full((numel,), float(rank + 1), dtype=torch.bfloat16, device=dev)
        # correctness (eager)
        y, lab_e = one(base.clone(), "eager")
        torch.cuda.synchronize()
        ok_e = bool(torch.all(y == 3).item())
        # eager timing
        x = torch.rand(numel, dtype=torch.bfloat16, device=dev) * 1e-3
        for _ in range(WARM):
            one(x.clone() if lab_e != "ca" else x, "eager")
        torch.cuda.synchronize()
        xs = [x.clone() for _ in range(4)] if lab_e != "ca" else [x]
        ev = [torch.cuda.Event(enable_timing=True) for _ in range(N_EAGER + 1)]
        dist.barrier(group=cpu)
        torch.cuda.synchronize()
        ev[0].record()
        for i in range(N_EAGER):
            one(xs[i % len(xs)], "eager")
            ev[i + 1].record()
        torch.cuda.synchronize()
        te = [ev[i].elapsed_time(ev[i + 1]) * 1e3 for i in range(N_EAGER)]
        dist.barrier(group=cpu)
        rec = {"tag": tag, "path": path, "mode": "eager", "tokens": n, "bytes": numel * 2, "taken": lab_e, "correct": ok_e,
               "us_med": round(statistics.median(te), 2), "us_p10": round(_q(te, 0.1), 2), "us_p90": round(_q(te, 0.9), 2),
               "n": N_EAGER, "ca_caps": caps, "env": envd}
        if rank == 0:
            s = json.dumps(rec)
            print(s, flush=True)
            if outp:
                with open(outp, "a") as f:
                    f.write(s + "\n")
        # graph: G_OPS chained all-reduces in one graph
        lab_g = None; ok_g = None; tg = []
        try:
            gin = torch.full((numel,), float(rank + 1), dtype=torch.bfloat16, device=dev)
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):   # warm the eager path on the capture stream (CA / pynccl lazy state)
                for _ in range(3):
                    one(gin.clone(), "graph")
            torch.cuda.current_stream().wait_stream(side)
            torch.cuda.synchronize()
            dist.barrier(group=cpu)
            g = torch.cuda.CUDAGraph()
            ctx = ca.capture() if ca is not None else None
            if ctx is not None:
                ctx.__enter__()
            try:
                with torch.cuda.graph(g):   # chained, no copies: CA out-of-place feeds the next op, NCCL works in place
                    y = gin
                    for k in range(G_OPS):
                        y, lab_g = one(y, "graph")
            finally:
                if ctx is not None:
                    ctx.__exit__(None, None, None)   # registers the captured CA inputs (both ranks, collective)
            torch.cuda.synchronize()
            dist.barrier(group=cpu)
            g.replay(); torch.cuda.synchronize()
            ok_g = bool(torch.all(y == 3 * 2 ** (G_OPS - 1)).item())   # 3, then doubled by every further op (exact in bf16)
            for _ in range(5):
                g.replay()
            torch.cuda.synchronize()
            evg = [torch.cuda.Event(enable_timing=True) for _ in range(G_REPS + 1)]
            dist.barrier(group=cpu)
            torch.cuda.synchronize()
            evg[0].record()
            for i in range(G_REPS):
                g.replay()
                evg[i + 1].record()
            torch.cuda.synchronize()
            tg = [evg[i].elapsed_time(evg[i + 1]) * 1e3 / G_OPS for i in range(G_REPS)]
            del g
        except Exception as ex:
            lab_g = f"graph failed: {ex!r}"[:200]
        dist.barrier(group=cpu)
        rec = {"tag": tag, "path": path, "mode": "graph", "tokens": n, "bytes": numel * 2, "taken": lab_g, "correct": ok_g,
               "us_med": round(statistics.median(tg), 2) if tg else None, "us_p10": round(_q(tg, 0.1), 2) if tg else None,
               "us_p90": round(_q(tg, 0.9), 2) if tg else None, "n": G_REPS * G_OPS if tg else 0, "env": envd}
        if rank == 0:
            s = json.dumps(rec)
            print(s, flush=True)
            if outp:
                with open(outp, "a") as f:
                    f.write(s + "\n")
        torch.cuda.empty_cache()
    # final pass, after all timing: launch grid of the collective kernel per size (both ranks run the ops, rank 0 profiles)
    for n in TOKENS:
        x = torch.rand(n * HIDDEN, dtype=torch.bfloat16, device=dev) * 1e-3
        dist.barrier(group=cpu)
        grids = _grids(lambda: one(x, "eager"), tmpdir, rank)
        dist.barrier(group=cpu)
        if rank == 0:
            s = json.dumps({"tag": tag, "path": path, "mode": "grid", "tokens": n, "grids": grids, "env": envd})
            print(s, flush=True)
            if outp:
                with open(outp, "a") as f:
                    f.write(s + "\n")
    dist.barrier(group=cpu)
    dist.destroy_process_group()


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[2] not in ("ca", "nccl"):
        sys.exit(__doc__)
    tag, path = sys.argv[1], sys.argv[2]
    outp = sys.argv[3] if len(sys.argv) > 3 else ""
    if torch.cuda.device_count() < 2:
        sys.exit("needs 2 visible GPUs")
    old = os.umask(0o077)
    tmpdir = tempfile.mkdtemp(prefix="parb_", dir=os.environ.get("TMPDIR"))
    mp.spawn(work, args=(2, tag, path, outp, _free_port(), tmpdir), nprocs=2)
    try:
        os.rmdir(tmpdir)
    except OSError:
        pass
