"""x3_graphgc.py -- does a CUDA graph replayed into a green-context stream respect the SM partition?
bf16 matmul 8192^3 timed: eager on full GPU / eager on an 8-SM green context / graph captured on a normal stream and
replayed on the green-context stream / graph captured on the green-context stream and replayed there."""
import ctypes, os, torch, statistics
from torch.cuda.streams import ExternalStream
lib = ctypes.CDLL(os.environ.get("VP_GC_LIB", "vp_gc.so"))
dev = torch.device("cuda")
res = {}
for k in (1, 8):
    gd = list(range(k)); gp = [g for g in range(16) if g not in gd]
    A = (ctypes.c_int * len(gp))(*gp); B = (ctypes.c_int * len(gd))(*gd)
    out = (ctypes.c_ulonglong * 2)(); sms = (ctypes.c_int * 2)()
    assert lib.vp_gc_streams(A, len(gp), B, len(gd), out, sms) == 0
    gs = ExternalStream(stream_ptr=out[1], device=dev); nsm = int(sms[1])
    a = torch.randn(8192, 8192, device=dev, dtype=torch.bfloat16); b = torch.randn_like(a); c = torch.empty_like(a)
    def t(fn, s):
        ts = []
        for _ in range(5):
            torch.cuda.synchronize()
            e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
            with torch.cuda.stream(s):
                e0.record(s); fn(); e1.record(s)
            torch.cuda.synchronize(); ts.append(e0.elapsed_time(e1))
        return statistics.median(ts[1:])
    mm = lambda: torch.matmul(a, b, out=c)
    full = torch.cuda.Stream()
    print(f"nsm={nsm} eager_full={t(mm, full):.3f} eager_gc={t(mm, gs):.3f}", flush=True)
    g1 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g1):
        mm()
    print(f"nsm={nsm} graph(captured normal)_on_full={t(g1.replay, full):.3f} graph(captured normal)_on_gc={t(g1.replay, gs):.3f}", flush=True)
    try:
        g2 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g2, stream=gs):
            mm()
        print(f"nsm={nsm} graph(captured on gc)_on_gc={t(g2.replay, gs):.3f}", flush=True)
    except Exception as e:
        print(f"nsm={nsm} capture on green-context stream failed: {type(e).__name__}", flush=True)
        torch.cuda.synchronize()
