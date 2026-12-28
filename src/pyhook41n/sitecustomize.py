"""pyhook41n -- pyhook41 (unchanged, exec of its source) + a runtime switch for the FA3 build used by PREFILL attention calls (docs/fa3-np-prereg.md).
Active only with VP_FA3N_CTL=<file of 8 int32, shared mmap> and VP_FA3N_LIB=<dir with fa3_B.so, fa3_N.so>. ctl[0] selects the arm, read on every prefill call:
  0 S    installed sgl_kernel FA3        1 B  self-built stock copy (control for the build)
  2 N    VP_NP=1 build: one tile per CTA, so SMs are handed back after every tile and the high-priority decode stream gets them first
  3 M32  installed FA3 with sm_margin=32 (persistent grid of 100)
  4 Q    per call: N while the scheduler's waiting queue is empty, else S (docs/fa3-switch-prereg.md; arms 4 and 5 added after job 1148567)
  5 W    per call: N while no waiting request is older than VP_FA3N_WAIT_MS (default 300), else S
ctl[1 + k] counts the calls served by build k = 0..3 (arms 4 and 5 count under 0 or 2); ctl[5] = 1 once the scheduler object has been found. Prefill FA3 calls are eager in L3 (they sit between the pieces of the prefill graph), so the switch acts at once.
Calls with max_seqlen_q <= 1 (decode) and calls made while a graph is being captured always use the installed kernel."""
import os, sys
_PH41 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pyhook41", "sitecustomize.py")
sys.path.insert(0, os.path.dirname(os.path.abspath(_PH41)))
with open(_PH41) as _f:
    exec(compile(_f.read(), _PH41, "exec"), {"__file__": _PH41, "__name__": "sitecustomize_ph41", "__builtins__": __builtins__})
if os.environ.get("VP_FA3N_CTL") and os.environ.get("VP_FA3N_LIB"):
    import importlib.abc, importlib.machinery

    def _patch(mod):
        import inspect, mmap, threading, time, types
        import torch
        fd = os.open(os.environ["VP_FA3N_CTL"], os.O_RDWR); ctl = memoryview(mmap.mmap(fd, 32)).cast("i")
        orig = mod.flash_attn_with_kvcache; src = open(mod.__file__).read(); P = list(inspect.signature(orig).parameters); iq, im = P.index("max_seqlen_q"), P.index("sm_margin")
        fns = [orig]; lock = threading.Lock(); sch = []; hooked = []; wait_s = float(os.environ.get("VP_FA3N_WAIT_MS", "300")) / 1e3

        def waiting():
            # the scheduler is taken from its own loop: SGLang freezes the GC after warm-up, so gc.get_objects() no longer lists it (job 1148627)
            if not sch and not hooked:
                m = sys.modules.get("sglang.srt.managers.scheduler")
                if m is None: return None
                hooked.append(1); f = m.Scheduler.process_input_requests

                def process_input_requests(self, *a, **kw):
                    if not sch: sch.append(self); ctl[5] = 1; m.Scheduler.process_input_requests = f; print("[vp_fa3n] scheduler found", file=sys.stderr, flush=True)
                    return f(self, *a, **kw)
                m.Scheduler.process_input_requests = process_input_requests
            return list(sch[0].waiting_queue) if sch else None

        def choose(arm):
            q = waiting()
            if q is None: return 0
            if arm == 4: return 0 if q else 2
            now = time.perf_counter(); return 0 if any(now - (r.time_stats.wait_queue_entry_time or now) > wait_s for r in q) else 2

        for v, ns in (("B", "sgl_kernel_fb"), ("N", "sgl_kernel_fn")):
            torch.ops.load_library(os.path.join(os.environ["VP_FA3N_LIB"], f"fa3_{v}.so")); m = types.ModuleType("vp_fa3_" + v)
            exec(compile(src.replace("torch.ops.sgl_kernel.", f"torch.ops.{ns}."), m.__name__, "exec"), m.__dict__); fns.append(m.flash_attn_with_kvcache)

        def flash_attn_with_kvcache(*a, **kw):
            mq = a[iq] if len(a) > iq else kw.get("max_seqlen_q")
            if mq is None or mq <= 1 or torch.cuda.is_current_stream_capturing(): return orig(*a, **kw)
            arm = ctl[0]
            if arm in (4, 5): arm = choose(arm)
            elif not 0 <= arm <= 3: arm = 0
            with lock: ctl[1 + arm] += 1
            if arm == 3:
                if len(a) > im: a = a[:im] + (32,) + a[im + 1:]
                else: kw["sm_margin"] = 32
                return orig(*a, **kw)
            return fns[arm](*a, **kw)

        mod.flash_attn_with_kvcache = flash_attn_with_kvcache
        print(f"[vp_fa3n] prefill FA3 switch installed (libs {[f.__module__ for f in fns]})", file=sys.stderr, flush=True)

    class _L(importlib.abc.Loader):
        def __init__(self, inner): self.inner = inner
        def create_module(self, spec): return self.inner.create_module(spec)
        def exec_module(self, module): self.inner.exec_module(module); _patch(module)

    class _F(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name != "sgl_kernel.flash_attn": return None
            spec = importlib.machinery.PathFinder.find_spec(name, path)
            if spec is not None and spec.loader is not None: spec.loader = _L(spec.loader)
            return spec
    sys.meta_path.insert(0, _F())
