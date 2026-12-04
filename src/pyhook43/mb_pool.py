"""G3 stream-reuse probe (pd/MEASURE.md "G3 SM-rung graph memory"): does a second CUDA graph captured into the SAME private
pool reuse the first graph's freed intermediate blocks when it is captured on the same stream vs another stream?
Each graph allocates and frees a chain of large temporaries (like a prefill pass). Prints pool growth (memory_reserved) per
graph. Expectation if the caching allocator keys free blocks by stream: graph 2 on stream A adds ~0, on stream B adds ~graph 1.
"""
import json
import torch


def body(x, n=6):
    y = x
    for _ in range(n):
        t = torch.empty(64 << 20, dtype=torch.float32, device="cuda")   # 256 MiB temporary, freed at the end of the step
        t.fill_(1.0)
        y = y + t[: y.numel()].view_as(y)
        del t
    return y


def run(second_on_other_stream):
    torch.cuda.empty_cache()
    pool = torch.cuda.graph_pool_handle()
    sa, sb = torch.cuda.Stream(), torch.cuda.Stream()
    x = torch.zeros(1 << 20, device="cuda")
    r0 = torch.cuda.memory_reserved()
    g1 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g1, pool=pool, stream=sa):
        o1 = body(x)
    r1 = torch.cuda.memory_reserved()
    g2 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g2, pool=pool, stream=sb if second_on_other_stream else sa):
        o2 = body(x)
    r2 = torch.cuda.memory_reserved()
    g1.replay(); g2.replay(); torch.cuda.synchronize()
    res = dict(second_stream="other" if second_on_other_stream else "same",
               graph1_MiB=(r1 - r0) / 2**20, graph2_MiB=(r2 - r1) / 2**20, ok=bool(torch.equal(o1, o2)))
    del g1, g2, o1, o2
    return res


if __name__ == "__main__":
    for other in (False, True):
        print("POOLPROBE " + json.dumps(run(other)), flush=True)
