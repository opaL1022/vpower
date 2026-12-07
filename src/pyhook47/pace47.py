"""pace47.py -- ctypes wrapper of vp_pace47.so (pyhook47, pd/MULTIGPU_P2_DESIGN.md 47: "own" layer mark under TP2).
Pacer47 IS a pyhook43 pace.Pacer (same slots / marks layout, set_rel / get / mark / pace_rel unchanged) loaded from VP_PACE47_LIB
(vp_pace47.cu includes pyhook43/vp_pace.cu, so every base symbol exists), plus a device-memory W accumulator and four kernels:
  wstop(stream, slot)    acc[slot] += now - marks[slot]          (before each prefill-thread all-reduce; captured into graphs)
  wstart(stream, slot)   marks[slot] = now                       (after it)
  pace_own(stream, slot) W = acc + now - mark; acc = 0; sleep f*W/65536 (f = slots[slot] at run time); mark = now after the sleep
  wreset(stream, slot)   acc[slot] = 0; marks[slot] = now        (first paced break of a prefill)
Construct it OUTSIDE stream capture (cudaMalloc / cudaHostAlloc): the device pointers are baked into the captured graph nodes,
so one Pacer47 must live for the whole process."""
import ctypes
import os

from pace import Pacer


class Pacer47(Pacer):
    def __init__(self, nslots=4, lib=None):
        lib = lib or os.environ.get("VP_PACE47_LIB")
        if not lib:
            raise RuntimeError("pyhook47: VP_BWA_MARK=own needs VP_PACE47_LIB (vp_pace47.so built from src/pyhook47/vp_pace47.cu)")
        super().__init__(nslots, lib=lib)
        w = ctypes.c_void_p()
        rc = self.lib.vpp47_acc(nslots, ctypes.byref(w))
        if rc != 0:
            raise RuntimeError(f"vpp47_acc rc {rc}")
        self.wacc_d = w

    def _s(self, stream):
        return ctypes.c_void_p(stream.cuda_stream)

    def wstop(self, stream, slot=0):
        rc = self.lib.vpp47_wstop(self._s(stream), self.m, self.wacc_d, slot)
        if rc != 0: raise RuntimeError(f"vpp47_wstop rc {rc}")

    def wstart(self, stream, slot=0):
        rc = self.lib.vpp47_wstart(self._s(stream), self.m, slot)
        if rc != 0: raise RuntimeError(f"vpp47_wstart rc {rc}")

    def pace_own(self, stream, slot=0):
        rc = self.lib.vpp47_pace_own(self._s(stream), self.d, self.m, self.wacc_d, slot, self.n)
        if rc != 0: raise RuntimeError(f"vpp47_pace_own rc {rc}")

    def wreset(self, stream, slot=0):
        rc = self.lib.vpp47_wreset(self._s(stream), self.m, self.wacc_d, slot)
        if rc != 0: raise RuntimeError(f"vpp47_wreset rc {rc}")

    def read_acc(self):
        """diagnostics only (synchronous cudaMemcpy; never while capturing): (W accumulators, invalid-W pace counts) per slot."""
        out = (ctypes.c_ulonglong * (2 * self.n))()
        rc = self.lib.vpp47_read_acc(self.wacc_d, self.n, out)
        if rc != 0: raise RuntimeError(f"vpp47_read_acc rc {rc}")
        return list(out[:self.n]), list(out[self.n:])
