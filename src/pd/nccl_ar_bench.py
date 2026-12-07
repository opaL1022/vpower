#!/usr/bin/env python3
"""nccl_ar_bench.py -- 2-GPU NCCL all-reduce latency (bf16), for the cost of NCCL_CGA_CLUSTER_SIZE=1 (P2 section 38).
usage: [NCCL_CGA_CLUSTER_SIZE=1] python3 nccl_ar_bench.py TAG
Sizes = prefill all-reduce payloads of Qwen3-30B-A3B (hidden 2048, bf16) for 64 .. 8192 tokens, plus 4096 B.
Each size: 20 warm-up, then 200 timed iterations captured between CUDA events (back to back), median of 5 blocks.
One JSON line per size from rank 0.
"""
import json
import os
import sys

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

TAG = sys.argv[1] if len(sys.argv) > 1 else "x"
SIZES = [4096] + [t * 2048 * 2 for t in (64, 256, 1024, 2048, 4096, 8192)]


def work(rank, world):
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29533")
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world, device_id=torch.device("cuda", rank))
    for nb in SIZES:
        x = torch.ones(nb // 2, dtype=torch.bfloat16, device="cuda")
        for _ in range(20):
            dist.all_reduce(x)
        torch.cuda.synchronize()
        meds = []
        for _ in range(5):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            dist.barrier(); torch.cuda.synchronize()
            a.record()
            for _ in range(200):
                dist.all_reduce(x)
            b.record(); torch.cuda.synchronize()
            meds.append(a.elapsed_time(b) * 1e3 / 200)
        meds.sort()
        if rank == 0:
            print(json.dumps({"tag": TAG, "cga_env": os.environ.get("NCCL_CGA_CLUSTER_SIZE", ""), "bytes": nb,
                              "tokens": nb // 4096 if nb >= 2048 * 2 * 64 else 0, "us_med": round(meds[2], 2),
                              "us_min": round(meds[0], 2), "us_max": round(meds[-1], 2)}), flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    mp.spawn(work, args=(2,), nprocs=2)
