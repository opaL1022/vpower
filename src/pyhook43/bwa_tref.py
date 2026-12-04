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


class FillTable(RefTable):
    """12-05 user decision ("缺的就補"): no window is dropped for a missing size, and the table learns from solo windows.
    lookup  : exact cell -> its value; between cells -> linear interpolation (estimate); above the largest cell -> constant-rate
              extrapolation, ms * size / cell_size (estimate); below the smallest cell -> that cell's time (estimate; small
              batches are overhead-bound). Estimates are counted (self.n_est).
    update  : ONLY from windows where the other side is idle (busy = 0): per key, the window median of the busy-time
              (normalised) ms is folded into the cell with EMA alpha; a size with no cell gets one (the measurement replaces
              the estimate). Windows where both sides are busy never update the table.
    keys    : decode = bs; prefill = ntok rounded to a multiple of PQ (64) tokens (2045..2047 -> 2048), ms scaled to the key;
              prefills below PQ tokens keep their exact size.
    """
    PQ = 64

    def __init__(self, dec, pre, meta=None, alpha=0.2):
        super().__init__(dec, pre, meta)
        self.alpha = alpha
        self.n_est = 0; self.n_upd = 0; self.n_new = 0

    @classmethod
    def load(cls, path, alpha=0.2):
        d = json.load(open(path))
        return cls(d["dec"], d["pre"], d.get("meta"), alpha)

    def _look(self, ks, vs, x):
        if not ks:
            return None
        i = bisect.bisect_left(ks, x)
        if i < len(ks) and ks[i] == x:
            return vs[i]
        self.n_est += 1
        if i == 0:
            return vs[0]   # below the smallest cell: its time (overhead-bound; a constant rate would predict ~0 ms)
        if i == len(ks):
            return vs[-1] * x / ks[-1]
        x0, x1, y0, y1 = ks[i - 1], ks[i], vs[i - 1], vs[i]
        return y0 + (y1 - y0) * (x - x0) / (x1 - x0)

    def pkey(self, n):
        return n if n < self.PQ else int(round(n / self.PQ)) * self.PQ   # tiny prefills (a few tokens) keep their own key

    def dec(self, bs):
        return self._look(self.dk, self.dv, bs) if bs > 0 else None

    def pre(self, ntok):
        if ntok <= 0:
            return None
        k = self.pkey(ntok)
        v = self._look(self.pk, self.pv, k)
        return None if v is None else v * ntok / k

    def _fold(self, ks, vs, key, ms):
        i = bisect.bisect_left(ks, key)
        if i < len(ks) and ks[i] == key:
            vs[i] = (1 - self.alpha) * vs[i] + self.alpha * ms; self.n_upd += 1
        else:
            ks.insert(i, key); vs.insert(i, ms); self.n_new += 1

    def update(self, kind, items):
        """kind 'dec' | 'pre'; items [(size, gpu_ms)] of ONE solo window (the other side idle)."""
        g = {}
        for size, ms in items:
            if size <= 0 or ms <= 0:
                continue
            if kind == "dec":
                g.setdefault(size, []).append(ms)
            else:
                k = self.pkey(size); g.setdefault(k, []).append(ms * k / size)
        for key, v in g.items():
            v = sorted(v); m = v[len(v) // 2]
            if kind == "dec":
                self._fold(self.dk, self.dv, key, m)
            else:
                self._fold(self.pk, self.pv, key, m)

    def snapshot(self):
        return dict(dec=dict(zip(self.dk, [round(x, 4) for x in self.dv])), pre=dict(zip(self.pk, [round(x, 4) for x in self.pv])))
