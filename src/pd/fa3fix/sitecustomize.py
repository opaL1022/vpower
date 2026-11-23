# vPower A0: minimal FA3 patch for SGLang mixed batches (--enable-mixed-chunk).
# MEASURE.md "續作 B": a mixed EXTEND batch (decode rows = 1-token extends + a prefill chunk) calls FA3 without
# scheduler_metadata and with num_splits=0 (runtime heuristic); for prefill chunks of 16..256 tokens the heuristic
# picks split-KV and the FlashAttnFwdCombine kernel grows to ~60-117 us/layer. This patch forces num_splits=1 for
# extend batches that contain both 1-token rows and longer rows. Pure prefill / pure decode batches are untouched.
# Enabled by VP_FA3_MIXED_SPLITS=<n> (the num_splits value to use, normally 1). Applied only when the batch has at
# least VP_FA3_MIN_DEC (default 32) one-token rows: fafix microbench (job 846871) showed bit-identical outputs and
# -0.18..-4.5 ms per step for bs>=64, but +0.1..+0.23 ms and non-identical logits at bs=16 with n<=64.
import os
import sys

_N = os.environ.get("VP_FA3_MIXED_SPLITS", "")
_TARGET = "sglang.srt.layers.attention.flashattention_backend"

if _N:
    import importlib.abc
    import importlib.machinery

    _n = int(_N)
    _mind = int(os.environ.get("VP_FA3_MIN_DEC", "32"))
    _count = [0, 0]

    def _patch(module):
        cls = getattr(module, "FlashAttentionBackend", None)
        if cls is None:
            print("[vp_fa3] FlashAttentionBackend not found", file=sys.stderr, flush=True)
            return
        orig = cls.forward_extend

        def forward_extend(self, q, k, v, layer, forward_batch, *a, **kw):
            lens = getattr(forward_batch, "extend_seq_lens_cpu", None)
            mixed = bool(lens) and max(lens) > 1 and sum(1 for x in lens if x == 1) >= _mind
            if not mixed:
                return orig(self, q, k, v, layer, forward_batch, *a, **kw)
            old = self.num_splits
            self.num_splits = _n
            try:
                if layer.layer_id == 0:
                    _count[0] += 1
                    if _count[0] in (1, 10, 100, 1000, 10000):
                        print(f"[vp_fa3] mixed extend batch #{_count[0]}: {len(lens)} reqs, max q {max(lens)}, "
                              f"num_splits {old} -> {_n}", file=sys.stderr, flush=True)
                return orig(self, q, k, v, layer, forward_batch, *a, **kw)
            finally:
                self.num_splits = old

        cls.forward_extend = forward_extend
        print(f"[vp_fa3] patched FlashAttentionBackend.forward_extend (mixed batches -> num_splits={_n})",
              file=sys.stderr, flush=True)

    class _Loader(importlib.abc.Loader):
        def __init__(self, inner):
            self.inner = inner

        def create_module(self, spec):
            return self.inner.create_module(spec)

        def exec_module(self, module):
            self.inner.exec_module(module)
            try:
                _patch(module)
            except Exception as e:
                print(f"[vp_fa3] patch failed: {e!r}", file=sys.stderr, flush=True)

    class _Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name != _TARGET:
                return None
            spec = importlib.machinery.PathFinder.find_spec(name, path)
            if spec is not None and spec.loader is not None:
                spec.loader = _Loader(spec.loader)
            return spec

    sys.meta_path.insert(0, _Finder())
