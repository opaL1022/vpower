"""pace.py -- ctypes wrapper of vp_pace.so (G3, pd/BWA_PLAN.md 7a). Pacer(nslots).pace(stream, slot) launches k_pace (graph-capturable);
Pacer.set(slot, ns) writes the sleep length in host-mapped memory (takes effect at the next execution, no re-capture);
Pacer.set_duty(slot, duty, t_work_ns) sets ns = t_work (1/duty - 1) (duty 1.0 -> 0 = the unthrottled rung).
Relative mode (size-independent): mark(stream, slot) before the paced kernel, pace_rel(stream, slot) after it; set_rel(slot, duty)
stores f = (1/duty - 1) * 65536 (duty 1.0 -> 0). Absolute and relative slots must not be mixed on one slot index."""
import ctypes, os
class Pacer:
    def __init__(self, nslots=8, lib=None):
        self.lib = ctypes.CDLL(lib or os.environ["VP_PACE_LIB"]); self.n = nslots
        h, d = ctypes.c_void_p(), ctypes.c_void_p()
        rc = self.lib.vpp_alloc(nslots, ctypes.byref(h), ctypes.byref(d))
        if rc != 0: raise RuntimeError(f"vpp_alloc rc {rc}")
        m = ctypes.c_void_p(); rc = self.lib.vpp_marks(nslots, ctypes.byref(m))
        if rc != 0: raise RuntimeError(f"vpp_marks rc {rc}")
        self.m = m; self.h, self.d = h, d; self.arr = (ctypes.c_ulonglong * nslots).from_address(h.value)
    def set(self, slot, ns): self.arr[slot] = int(max(0, ns))
    def get(self, slot): return int(self.arr[slot])
    def set_duty(self, slot, duty, t_work_ns): self.set(slot, 0 if duty >= 1.0 else t_work_ns * (1.0 / duty - 1.0))
    def pace(self, stream, slot=0):
        rc = self.lib.vpp_pace(ctypes.c_void_p(stream.cuda_stream), self.d, slot)
        if rc != 0: raise RuntimeError(f"vpp_pace rc {rc}")
    def set_rel(self, slot, duty): self.set(slot, 0 if duty >= 1.0 else round((1.0 / duty - 1.0) * 65536))
    def mark(self, stream, slot=0):
        rc = self.lib.vpp_mark(ctypes.c_void_p(stream.cuda_stream), self.m, slot)
        if rc != 0: raise RuntimeError(f"vpp_mark rc {rc}")
    def pace_rel(self, stream, slot=0):
        rc = self.lib.vpp_pace_rel(ctypes.c_void_p(stream.cuda_stream), self.d, self.m, slot)
        if rc != 0: raise RuntimeError(f"vpp_pace_rel rc {rc}")
