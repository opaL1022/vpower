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

    class _FixFinder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name != _TARGET:
                return None
            spec = importlib.machinery.PathFinder.find_spec(name, path)
            if spec is not None and spec.loader is not None:
                spec.loader = _FixLoader(spec.loader)
            return spec

    sys.meta_path.insert(0, _FixFinder())
