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
        ah, ad = ctypes.c_void_p(), ctypes.c_void_p()
        rc = self.lib.vpp_alloc(2 * nslots, ctypes.byref(ah), ctypes.byref(ad))
        if rc != 0: raise RuntimeError(f"vpp_alloc(acc) rc {rc}")
        self.acc_d = ad; self.acc = (ctypes.c_ulonglong * (2 * nslots)).from_address(ah.value)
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
    # ---- calibrated variants (k_mark2 / k_pace_rel2 accumulate W and T in host-mapped memory)
    def mark2(self, stream, slot=0, acc_on=True):
        rc = self.lib.vpp_mark2(ctypes.c_void_p(stream.cuda_stream), self.m, self.acc_d, slot, int(bool(acc_on)))
        if rc != 0: raise RuntimeError(f"vpp_mark2 rc {rc}")
    def pace_rel2(self, stream, slot=0):
        rc = self.lib.vpp_pace_rel2(ctypes.c_void_p(stream.cuda_stream), self.d, self.m, self.acc_d, slot)
        if rc != 0: raise RuntimeError(f"vpp_pace_rel2 rc {rc}")
    def wt(self, slot=0): return int(self.acc[2 * slot]), int(self.acc[2 * slot + 1])
    def smids(self, stream, blocks, out_ptr):
        rc = self.lib.vpp_smids(ctypes.c_void_p(stream.cuda_stream), blocks, ctypes.c_void_p(out_ptr))
        if rc != 0: raise RuntimeError(f"vpp_smids rc {rc}")
class Calib:
    """Online duty calibration of one slot (no controller rule; an actuator correction). target duty d -> f = (1/d - 1) * c.
    update(): realised duty dh = dW / dT since the last update (device timestamps written when the mark / pace kernels run);
    c *= ((1/d - 1) / (1/dh - 1)) ** gain, clamped to [cmin, cmax]; skipped when dT < min_ns (too little data) or d >= 1."""
    def __init__(self, pacer, slot=0, gain=0.5, cmin=0.5, cmax=2.0, min_ns=2_000_000):
        self.P, self.slot, self.gain, self.cmin, self.cmax, self.min_ns = pacer, slot, gain, cmin, cmax, min_ns
        self.d = 1.0; self.c = 1.0; self.last = pacer.wt(slot); self.dh = None
    def set_target(self, d):
        self.d = d; self._push()
    def _push(self): self.P.set(self.slot, 0 if self.d >= 1.0 else round((1.0 / self.d - 1.0) * self.c * 65536))
    def update(self):
        w, t = self.P.wt(self.slot); dw, dt = w - self.last[0], t - self.last[1]
        if dt < self.min_ns: return None
        self.last = (w, t); self.dh = dh = min(0.999, max(0.01, dw / dt)) if dt > 0 else None
        if self.d < 1.0 and dh is not None and dh < 0.999:
            r = (1.0 / self.d - 1.0) / (1.0 / dh - 1.0)
            self.c = min(self.cmax, max(self.cmin, self.c * r ** self.gain)); self._push()
        return dh
