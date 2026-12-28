"""fa3np_check.py -- correctness and solo cost of the self-built prefill FA3 (jobs/fa3np_build.job.sh) against the installed sgl_kernel, in the L3 serving shape:
Qwen3-30B-A3B attention (32 q / 4 kv heads, d 128, bf16), page_size 256, varlen q (so pack_gqa), causal, scheduler metadata computed once.
usage: python3 fa3np_check.py LIBDIR      libs: fa3_B.so (stock source, ops in sgl_kernel_fb)  fa3_N.so (VP_NP=1 on the prefill unit, ops in sgl_kernel_fn)
prints one line per case and arm: bitwise equality with the installed kernel, median time alone, grid and scheduler seen by the profiler. last line: CHECK OK | CHECK FAIL"""
import collections, ctypes, json, os, random, statistics as st, sys, tempfile, types
import torch
LD = sys.argv[1]; dev = torch.device("cuda"); torch.manual_seed(5); rnd = random.Random(5)
import sgl_kernel
from sgl_kernel.flash_attn import flash_attn_with_kvcache as fa_s, get_scheduler_metadata as meta
SRC = open(os.path.join(os.path.dirname(sgl_kernel.__file__), "flash_attn.py")).read()
def load(v, ns):
    torch.ops.load_library(os.path.join(LD, f"fa3_{v}.so")); m = types.ModuleType(ns); s = SRC.replace("torch.ops.sgl_kernel.", f"torch.ops.{ns}."); assert ns in s
    exec(compile(s, ns, "exec"), m.__dict__); return m.flash_attn_with_kvcache
F = {"S": (fa_s, 0), "B": (load("B", "sgl_kernel_fb"), 0), "N": (load("N", "sgl_kernel_fn"), 0), "M32": (fa_s, 32)}
P, NP = 256, 400
kc = torch.randn(NP, P, 4, 128, device=dev, dtype=torch.bfloat16); vc = torch.randn(NP, P, 4, 128, device=dev, dtype=torch.bfloat16)
bad = 0
def case(name, reqs):
    global bad
    n = [r[1] for r in reqs]; tot = [r[0] + r[1] for r in reqs]; b = len(reqs); mp = max(-(-t // P) for t in tot)
    pages = rnd.sample(range(NP), sum(-(-t // P) for t in tot)); pt = torch.zeros(b, mp, dtype=torch.int32); i = 0
    for r, t in enumerate(tot):
        k = -(-t // P); pt[r, :k] = torch.tensor(pages[i:i + k]); i += k
    pt = pt.to(dev); cu = torch.tensor([0] + list(__import__("itertools").accumulate(n)), dtype=torch.int32, device=dev); sl = torch.tensor(tot, dtype=torch.int32, device=dev)
    q = torch.randn(sum(n), 32, 128, device=dev, dtype=torch.bfloat16)
    md = meta(b, max(n), mp * P, 32, 4, 128, sl, cu_seqlens_q=cu, page_size=P, causal=True)
    kw = dict(cache_seqlens=sl, page_table=pt, cu_seqlens_q=cu, max_seqlen_q=max(n), softmax_scale=128 ** -0.5, causal=True, scheduler_metadata=md)
    ref = F["S"][0](q, kc, vc, **kw); tiles = -(-max(n) * 8 // 128) * 4 * b; out = []
    for a, (f, m) in F.items():
        eq = all(torch.equal(f(q, kc, vc, sm_margin=m, **kw), ref) for _ in range(5)); T = []
        for _ in range(40):
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True); torch.cuda.synchronize(); e0.record(); f(q, kc, vc, sm_margin=m, **kw); e1.record(); e1.synchronize(); T.append(e0.elapsed_time(e1) * 1e3)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as pr: f(q, kc, vc, sm_margin=m, **kw); torch.cuda.synchronize()
        fd, p = tempfile.mkstemp(suffix=".json"); os.close(fd); pr.export_chrome_trace(p); ev = [e for e in json.load(open(p))["traceEvents"] if "device_kernel" in e.get("name", "") and e.get("cat") == "kernel"]; os.unlink(p)
        g = [e["args"].get("grid") for e in ev]; sch = ["single-tile" if "SingleTileScheduler" in e["name"] else "persistent" if "PersistentTileScheduler" in e["name"] else "?" for e in ev]
        want = "single-tile" if a == "N" else "persistent"; gn = 1
        for x in (g[0] if g and g[0] else [0]): gn *= x
        ok = eq and sch == [want] and gn == (tiles if a == "N" else 132 - m); bad += not ok; out.append((a, st.median(T)))
        print(f"{name:14s} {a:4s} bitwise {'same' if eq else 'DIFFERENT'}  alone {st.median(T):7.0f} us ({st.median(T) / out[0][1]:.3f}x)  grid {g} {sch}  {'ok' if ok else 'BAD (want ' + want + ' grid ' + str(tiles if a == 'N' else 132 - m) + ')'}", flush=True)
case("0:2048", [(0, 2048)]); case("0:4096", [(0, 4096)]); case("4096:4096", [(4096, 4096)]); case("mixed batch", [(4096, 4096), (0, 700), (1024, 2048)]); case("0:137", [(0, 137)]); case("0:8192", [(0, 8192)]); case("2 x 0:8192", [(0, 8192), (0, 8192)])
print("CHECK FAIL" if bad else "CHECK OK")
sys.exit(1 if bad else 0)
