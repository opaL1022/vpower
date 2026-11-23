# vPower: GPC-aware layouts for SGLang PD-multiplexing (pdmux).
# When VP_PDMUX_LAYOUT is set, sgl_kernel.spatial.create_greenctx_stream_by_value(prefill_sm, decode_sm) is replaced:
# the two green-context streams are built from explicit 8-SM groups (vp_gc.so) instead of "first N SMs / the rest".
#   VP_PDMUX_LAYOUT=spread : decode = half of every GPC (groups 0..7), prefill = the other halves + remainder
#   VP_PDMUX_LAYOUT=conc   : decode = 4 whole GPCs (1,8,2,9,3,10,4,11), prefill = the rest
# Group g<8 = GPC g TPC0-3, 7+g = GPC g TPC4-7, 15 = remainder (from the per-SM clock map on H200).
# VP_PDMUX_SMIDS=1 prints the SM ids each created stream actually runs on (also for the unpatched default).
import os
import sys

_layout = os.environ.get("VP_PDMUX_LAYOUT", "")
_probe = os.environ.get("VP_PDMUX_SMIDS", "")
LAYOUTS = {
    "spread": ([8, 9, 10, 11, 12, 13, 14, 15], [0, 1, 2, 3, 4, 5, 6, 7]),
    "conc": ([0, 15, 5, 12, 6, 13, 7, 14], [1, 8, 2, 9, 3, 10, 4, 11]),
}

if _layout or _probe:
    try:
        import ctypes
        import torch
        import sgl_kernel.spatial as _sp
        from torch.cuda.streams import ExternalStream

        _lib = ctypes.CDLL(os.environ.get("VP_GC_LIB", "vp_gc.so"))
        _orig = _sp.create_greenctx_stream_by_value

        def _smids(stream_ptr):
            buf = (ctypes.c_int * 256)()
            n = _lib.vp_gc_smids(ctypes.c_ulonglong(stream_ptr), buf, 256)
            ids = list(buf[: max(0, min(n, 256))])
            return n, ids

        def _patched(SM_a, SM_b, device_id=None):
            if device_id is None:
                device_id = torch.cuda.current_device()
            if _layout in LAYOUTS:
                ga, gb = LAYOUTS[_layout]
                A = (ctypes.c_int * len(ga))(*ga); B = (ctypes.c_int * len(gb))(*gb)
                out = (ctypes.c_ulonglong * 2)(); sms = (ctypes.c_int * 2)()
                rc = _lib.vp_gc_streams(A, len(ga), B, len(gb), out, sms)
                if rc != 0:
                    raise RuntimeError(f"vp_gc_streams failed rc={rc}")
                dev = torch.device(f"cuda:{device_id}")
                sa, sb = ExternalStream(stream_ptr=out[0], device=dev), ExternalStream(stream_ptr=out[1], device=dev)
                print(f"[vp_pdmux] layout={_layout} requested ({SM_a},{SM_b}) -> prefill {sms[0]} SMs groups {ga}, "
                      f"decode {sms[1]} SMs groups {gb}", file=sys.stderr, flush=True)
            else:
                sa, sb = _orig(SM_a, SM_b, device_id)
                print(f"[vp_pdmux] default spatial streams ({SM_a},{SM_b})", file=sys.stderr, flush=True)
            if _probe:
                for nm, s in (("prefill", sa), ("decode", sb)):
                    n, ids = _smids(s.cuda_stream)
                    print(f"[vp_pdmux] {nm} stream runs on {n} SMs: {ids}", file=sys.stderr, flush=True)
            return sa, sb

        _sp.create_greenctx_stream_by_value = _patched
        import sgl_kernel as _sk
        if hasattr(_sk, "create_greenctx_stream_by_value"):
            _sk.create_greenctx_stream_by_value = _patched
    except Exception as e:  # never break the interpreter
        print(f"[vp_pdmux] hook not installed: {e!r}", file=sys.stderr, flush=True)


# SGLang 0.5.19 pdmux bit-rot: the mixin reads self.gpu_id / self.tp_size, which Scheduler moved into self.ps
# (AttributeError for every pdmux run, hook or not). When VP_PDMUX_FIX is set, add a __getattr__ fallback to
# self.ps right after that module is imported -- no eager sglang import.
# vPower prefill admission control for pdmux (VP_PDMUX_CTL=fixed|itl|therm).
# Knob: pdmux's split_forward_token_budget (layers of the split prefill launched per decode iteration =
# budget // prefill tokens). The controller thread (scheduler process only) reads the decode-step interval
# (time between decode batch results) and NVML, and sets the budget:
#   fixed : budget = VP_PDMUX_BUDGET (log only)
#   itl   : AIMD on decode-step p90 vs VP_PDMUX_SLO_MS (halve when over, +VP_PDMUX_STEP when < 0.8*SLO)
#   therm : itl + cut 30% while NVML reports a thermal / power-cap clock event or temp >= VP_PDMUX_TEMP_C
# Every 100 ms a CSV row goes to VP_PDMUX_LOG.
def _install_ctl(cls):
    import collections
    import threading
    import time

    mode = os.environ.get("VP_PDMUX_CTL", "fixed")
    b0 = int(os.environ.get("VP_PDMUX_BUDGET", "65536"))
    slo = float(os.environ.get("VP_PDMUX_SLO_MS", "15")) / 1000.0
    step = int(os.environ.get("VP_PDMUX_STEP", "2048"))
    bmin, bmax = int(os.environ.get("VP_PDMUX_BMIN", "1024")), int(os.environ.get("VP_PDMUX_BMAX", "65536"))
    tlim = float(os.environ.get("VP_PDMUX_TEMP_C", "59"))
    logp = os.environ.get("VP_PDMUX_LOG", "")
    st = {"budget": b0, "ts": collections.deque(maxlen=4096), "started": False,
          "dec": collections.deque(maxlen=4096), "pf": collections.deque(maxlen=4096), "pend": None}

    class _Cfg:
        def __init__(self, inner):
            object.__setattr__(self, "_inner", inner)

        def __getattr__(self, name):
            if name == "split_forward_token_budget":
                return st["budget"]
            return getattr(object.__getattribute__(self, "_inner"), name)

    def _loop():
        try:
            import pynvml
            pynvml.nvmlInit()
            h = pynvml.nvmlDeviceGetHandleByIndex(0)  # one GPU per job (cgroup-restricted)
        except Exception as e:
            print(f"[vp_ctl] nvml unavailable: {e!r}", file=sys.stderr, flush=True)
            h = None
        THERM = 0x20 | 0x40 | 0x8  # sw thermal, hw thermal, hw slowdown
        PCAP = 0x4
        f = open(logp, "w", buffering=1) if logp else None
        if f:
            f.write("t,budget,n_steps,step_p50_ms,step_p90_ms,power_w,sm_mhz,temp_c,reasons,dec_gpu_p50_ms,dec_cpu_p50_ms,pf_cpu_ms_per_s,n_pf\n")
        t0 = time.perf_counter()
        last_adj = 0.0
        while True:
            time.sleep(0.1)
            now = time.perf_counter()
            ts = [t for t in list(st["ts"]) if now - t < 0.5]
            iv = sorted(b - a for a, b in zip(ts, ts[1:]) if b - a < 0.2)
            p50 = iv[len(iv) // 2] if iv else 0.0
            p90 = iv[int(len(iv) * 0.9)] if iv else 0.0
            pw = mhz = tc = 0
            rs = 0
            if h is not None:
                try:
                    pw = pynvml.nvmlDeviceGetPowerUsage(h) / 1000.0
                    mhz = pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_SM)
                    tc = pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU)
                    rs = pynvml.nvmlDeviceGetCurrentClocksEventReasons(h)
                except Exception:
                    pass
            b = st["budget"]
            if mode in ("itl", "therm") and len(iv) >= 5 and now - last_adj >= 0.2:
                if p90 > slo:
                    b = max(bmin, b // 2); last_adj = now
                elif p90 < 0.8 * slo:
                    b = min(bmax, b + step)
                if mode == "therm" and ((rs & (THERM | PCAP)) or tc >= tlim):
                    b = max(bmin, int(b * 0.7)); last_adj = now
                st["budget"] = b
            if f:
                dk = [d for d in list(st["dec"]) if now - d[0] < 0.5]
                pk = [d for d in list(st["pf"]) if now - d[0] < 0.5]
                g50 = sorted(d[1] for d in dk)[len(dk) // 2] if dk else 0.0
                c50 = sorted(d[2] for d in dk)[len(dk) // 2] if dk else 0.0
                pfs = sum(d[1] for d in pk) / 0.5
                f.write(f"{now - t0:.2f},{b},{len(iv)},{p50 * 1e3:.2f},{p90 * 1e3:.2f},{pw:.0f},{mhz},{tc},{rs},"
                        f"{g50:.2f},{c50:.2f},{pfs:.1f},{len(pk)}\n")

    orig_init = cls.init_pdmux

    def init_pdmux(self):
        orig_init(self)
        self.pdmux_config = _Cfg(self.pdmux_config)
        orig_pbr = self.process_batch_result

        def pbr(batch, result):
            r = orig_pbr(batch, result)
            try:
                if batch.forward_mode.is_decode():
                    st["ts"].append(time.perf_counter())
                    pend = st["pend"]
                    if pend is not None:
                        st["pend"] = None
                        pend[1].synchronize()
                        st["dec"].append((time.perf_counter(), pend[0].elapsed_time(pend[1]), pend[2]))
            except Exception:
                pass
            return r

        self.process_batch_result = pbr
        orig_rb = self.run_batch

        def rb(batch, *a, **k):
            import torch
            try:
                is_dec = batch.forward_mode.is_decode()
            except Exception:
                is_dec = False
            t = time.perf_counter()
            e0 = None
            if is_dec:
                e0 = torch.cuda.Event(enable_timing=True); e0.record()
            r = orig_rb(batch, *a, **k)
            dt = (time.perf_counter() - t) * 1e3
            if is_dec:
                e1 = torch.cuda.Event(enable_timing=True); e1.record()
                st["pend"] = (e0, e1, dt)
            else:
                st["pf"].append((time.perf_counter(), dt))
            return r

        self.run_batch = rb
        if not st["started"]:
            st["started"] = True
            threading.Thread(target=_loop, daemon=True).start()
        print(f"[vp_ctl] pdmux admission control mode={mode} budget0={b0} slo={slo * 1e3:.1f}ms", file=sys.stderr, flush=True)

    cls.init_pdmux = init_pdmux


if os.environ.get("VP_PDMUX_FIX"):
    import importlib.abc
    import importlib.machinery

    _TARGET = "sglang.srt.multiplex.multiplexing_mixin"

    class _FixLoader(importlib.abc.Loader):
        def __init__(self, inner):
            self.inner = inner

        def create_module(self, spec):
            return self.inner.create_module(spec)

        def exec_module(self, module):
            self.inner.exec_module(module)
            cls = getattr(module, "SchedulerMultiplexMixin", None)
            if cls is not None and "__getattr__" not in cls.__dict__:
                # Scheduler moved gpu_id / tp_size / ... into self.ps (parallel state); pdmux still uses the old
                # names. Fall back to self.ps.<name> only when normal lookup fails.
                def _fallback(self, name):
                    if name == "ps":
                        raise AttributeError(name)
                    try:
                        ps = object.__getattribute__(self, "ps")
                    except AttributeError:
                        raise AttributeError(name)
                    if hasattr(ps, name):
                        return getattr(ps, name)
                    raise AttributeError(name)
                cls.__getattr__ = _fallback
                print("[vp_pdmux] patched SchedulerMultiplexMixin: missing attrs fall back to self.ps", file=sys.stderr, flush=True)
            if cls is not None and os.environ.get("VP_PDMUX_CTL"):
                _install_ctl(cls)

    class _FixFinder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name != _TARGET:
                return None
            spec = importlib.machinery.PathFinder.find_spec(name, path)
            if spec is not None and spec.loader is not None:
                spec.loader = _FixLoader(spec.loader)
            return spec

    sys.meta_path.insert(0, _FixFinder())
