"""Progress T per window for the BWA controller in serving (12-05 user decision: busy-time denominator + offline reference).

T_side = (work done in the window / GPU busy time of that side in the window) / (solo reference rate for the same composition)
       = sum(ref_ms(size) for each item) / sum(gpu_ms for each item)

items
  decode : one per decode step: (bs, gpu_ms)                  gpu_ms = start..end event of the step on the decode stream
  prefill: one per layer interval: (ntok, gpu_ms)             gpu_ms = between consecutive attention-break events of one
                                                              prefill call (one full layer); ref_ms = solo per-layer time
Both sides may be busy at the same time (overlap counts for both). A side without items in the window gives no T; a side whose
busy time is below min_busy_ms gives no T. Sizes outside the measured table are NOT clamped: they are dropped and counted.
Used by pyhook43 sitecustomize (_loop) and by the offline replay (tref_replay.py), so both evaluate the same function.
"""
import bisect
import json


class RefTable:
    """dec: {bs: step_ms}, pre: {ntok: layer_ms}; linear interpolation between measured sizes, None outside."""

    def __init__(self, dec, pre, meta=None):
        self.dk = sorted(int(k) for k in dec); self.dv = [float(dec[k] if k in dec else dec[str(k)]) for k in self.dk]
        self.pk = sorted(int(k) for k in pre); self.pv = [float(pre[k] if k in pre else pre[str(k)]) for k in self.pk]
        self.meta = meta or {}

    @classmethod
    def load(cls, path):
        d = json.load(open(path))
        return cls(d["dec"], d["pre"], d.get("meta"))

    @staticmethod
    def _interp(ks, vs, x):
        if not ks or x < ks[0] or x > ks[-1]:
            return None
        i = bisect.bisect_left(ks, x)
        if ks[i] == x:
            return vs[i]
        x0, x1, y0, y1 = ks[i - 1], ks[i], vs[i - 1], vs[i]
        return y0 + (y1 - y0) * (x - x0) / (x1 - x0)

    def dec(self, bs):
        return self._interp(self.dk, self.dv, bs)

    def pre(self, ntok):
        return self._interp(self.pk, self.pv, ntok)


def side_T(items, ref_fn, min_busy_ms):
    """items: [(size, gpu_ms)] -> (T or None, busy_ms, n_used, n_miss)."""
    busy = 0.0; refsum = 0.0; used = 0; miss = 0
    for size, ms in items:
        r = ref_fn(size)
        if r is None or ms <= 0:
            miss += 1
            continue
        busy += ms; refsum += r; used += 1
    if used == 0 or busy < min_busy_ms:
        return None, busy, used, miss
    return refsum / busy, busy, used, miss


def window_T(dec_items, pre_items, ref, min_busy_ms=5.0):
    tv, bd, ud, md = side_T(dec_items, ref.dec, min_busy_ms)
    tl, bp, up, mp = side_T(pre_items, ref.pre, min_busy_ms)
    return dict(tv=tv, tl=tl, bd=bd, bp=bp, ud=ud, up=up, miss_d=md, miss_p=mp)
