"""x3_v6py.py -- ctypes wrapper for x3_v6.so (vp6_decode). cfg = TMA*1000 + NW*100 + STAGES (BLOCK_N = 16*NW); flags / pgrid -> vp6_decode2."""
import ctypes, os, torch
_lib = None
def lib():
    global _lib
    if _lib is None:
        _lib = ctypes.CDLL(os.environ.get("VP_V6_LIB", os.path.join(os.path.dirname(os.path.abspath(__file__)), "x3_v6.so")))
        _lib.vp6_decode.restype = ctypes.c_int
        _lib.vp6_decode.argtypes = [ctypes.c_ulonglong] * 8 + [ctypes.c_int] * 6 + [ctypes.c_float, ctypes.c_int, ctypes.c_ulonglong, ctypes.c_longlong]
        if hasattr(_lib, "vp6_decode2"):
            _lib.vp6_decode2.restype = ctypes.c_int
            _lib.vp6_decode2.argtypes = _lib.vp6_decode.argtypes + [ctypes.c_int, ctypes.c_int]
    return _lib
class V6:
    def __init__(self, bs, hq, d, splits, cfg, dev, flags=0, pgrid=0):
        """flags: 1 = separate K / V mbarriers, 2 = persistent grid of pgrid CTAs (vp6_decode2)"""
        self.splits, self.cfg, self.flags, self.pgrid = splits, cfg, flags, pgrid
        self.out = torch.empty(bs, hq, d, device=dev, dtype=torch.bfloat16)
        self.wo = torch.empty(bs * hq * max(1, splits) * d, device=dev, dtype=torch.float32)
        self.wl = torch.empty(bs * hq * max(1, splits), device=dev, dtype=torch.float32)
    def __call__(self, q, kp, vp, pt, sl, scale, out=None):
        o = self.out if out is None else out
        bs, hq, d = q.shape; page, hk = kp.shape[1], kp.shape[2]
        args = (q.data_ptr(), kp.data_ptr(), vp.data_ptr(), pt.data_ptr(), sl.data_ptr(), o.data_ptr(),
                self.wo.data_ptr(), self.wl.data_ptr(), bs, hq, hk, pt.stride(0), page, self.splits,
                float(scale) * 1.4426950408889634, self.cfg, torch.cuda.current_stream().cuda_stream, kp.shape[0] * page)
        rc = lib().vp6_decode2(*args, self.flags, self.pgrid) if self.flags else lib().vp6_decode(*args)
        if rc != 0: raise RuntimeError(f"vp6_decode rc={rc}")
        return o
class V7(V6):
    """vp7 (all kv heads per CTA, whole 1-KB rows per TMA box): cfg = NWG*10 + STAGES; flags 2 persistent, 8 no-compute, 16 skip-rescale"""
    def __call__(self, q, kp, vp, pt, sl, scale, out=None):
        o = self.out if out is None else out
        bs, hq, d = q.shape; page, hk = kp.shape[1], kp.shape[2]
        L = lib()
        if not hasattr(L, "_v7"):
            L.vp7_decode.restype = ctypes.c_int
            L.vp7_decode.argtypes = L.vp6_decode.argtypes + [ctypes.c_int, ctypes.c_int]; L._v7 = True
        rc = L.vp7_decode(q.data_ptr(), kp.data_ptr(), vp.data_ptr(), pt.data_ptr(), sl.data_ptr(), o.data_ptr(),
                          self.wo.data_ptr(), self.wl.data_ptr(), bs, hq, hk, pt.stride(0), page, self.splits,
                          float(scale) * 1.4426950408889634, self.cfg, torch.cuda.current_stream().cuda_stream, kp.shape[0] * page,
                          self.flags, self.pgrid)
        if rc != 0: raise RuntimeError(f"vp7_decode rc={rc}")
        return o
class V8(V6):
    """vp8: K by per-warp LDG into registers, V by TMA. cfg = MINB*1000 + NW*100 + STAGES"""
    def __call__(self, q, kp, vp, pt, sl, scale, out=None):
        o = self.out if out is None else out
        bs, hq, d = q.shape; page, hk = kp.shape[1], kp.shape[2]
        L = lib()
        if not hasattr(L, "_v8"):
            L.vp8_decode.restype = ctypes.c_int; L.vp8_decode.argtypes = L.vp6_decode.argtypes; L._v8 = True
        rc = L.vp8_decode(q.data_ptr(), kp.data_ptr(), vp.data_ptr(), pt.data_ptr(), sl.data_ptr(), o.data_ptr(),
                          self.wo.data_ptr(), self.wl.data_ptr(), bs, hq, hk, pt.stride(0), page, self.splits,
                          float(scale) * 1.4426950408889634, self.cfg, torch.cuda.current_stream().cuda_stream, kp.shape[0] * page)
        if rc != 0: raise RuntimeError(f"vp8_decode rc={rc}")
        return o
class V9(V6):
    """vp9: persistent v6 with dynamic (atomic) item claiming. cfg = J*10000 + NW*100 + STAGES; pgrid = CTAs"""
    def __init__(self, bs, hq, d, splits, cfg, dev, flags=0, pgrid=0):
        super().__init__(bs, hq, d, splits, cfg, dev, flags, pgrid)
        self.ctr = torch.zeros(16, device=dev, dtype=torch.int32)
    def __call__(self, q, kp, vp, pt, sl, scale, out=None):
        o = self.out if out is None else out
        bs, hq, d = q.shape; page, hk = kp.shape[1], kp.shape[2]
        L = lib()
        if not hasattr(L, "_v9"):
            L.vp9_decode.restype = ctypes.c_int; L.vp9_decode.argtypes = L.vp6_decode.argtypes + [ctypes.c_ulonglong, ctypes.c_int]; L._v9 = True
        rc = L.vp9_decode(q.data_ptr(), kp.data_ptr(), vp.data_ptr(), pt.data_ptr(), sl.data_ptr(), o.data_ptr(),
                          self.wo.data_ptr(), self.wl.data_ptr(), bs, hq, hk, pt.stride(0), page, self.splits,
                          float(scale) * 1.4426950408889634, self.cfg, torch.cuda.current_stream().cuda_stream, kp.shape[0] * page,
                          self.ctr.data_ptr(), self.pgrid)
        if rc != 0: raise RuntimeError(f"vp9_decode rc={rc}")
        return o
