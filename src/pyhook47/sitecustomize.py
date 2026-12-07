"""pyhook47 -- BWA M2b on TP2 same-GPU PD (pd/MULTIGPU_P2_DESIGN.md 43 / 43.1). Copy of pyhook46's loader (pyhook41..46 are not
modified) that loads the generated src/pyhook47/ph41tb.py (= pyhook46 ph41t + runtime decode-yield k read from the agreed rung,
make_ph41tb.py) and pyhook47's tp2_route (snap carries the requested BWA rung) / tp2_probe (verbatim copy of pyhook46's), then,
with VP_BWA=1, installs bwa_tp2 (pyhook45's BWA layer without the SM axis; controller on rank 0 only).
--- pyhook46 docstring follows ---
pyhook46 -- TP2 same-GPU PD (pd/MULTIGPU_P2_DESIGN.md; coordinator approval 12-06). NOT a modification of pyhook41..45.

Loaded in every Python process of an arm (PYTHONPATH=pyhook46):
  1. import hooks: sglang.srt.distributed.parallel_state -> tp2_route.patch_parallel_state (thread-local pdmux flag, code objects
     swapped in place) + tp2_probe.patch_group_coordinator (collective usage by thread / P flag / group);
     sglang.srt.distributed.bootstrap -> tp2_route.patch_bootstrap (router after initialize_model_parallel);
     decode_cuda_graph_runner -> tp2_probe.patch_decode_runner (step log, D probe); scheduler -> tp2_probe.patch_scheduler
     (rank check, heartbeat, cost report).
  2. exec of the generated src/pyhook46/ph41t.py (= pyhook41 + agreement points, make_ph41t.py) -- every pyhook41 feature keeps
     its env switch; the generated globals are handed to tp2_probe (prefill-in-flight flag).
For mixed arms (no --enable-pdmux) the router is not installed and no agreement call happens; only the probes run.
"""
import importlib.abc
import importlib.machinery
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
_P41D = os.environ.get("VP_PH41_DIR") or os.path.join(_HERE, "..", "pyhook41")
if os.path.abspath(_P41D) not in sys.path:
    sys.path.append(os.path.abspath(_P41D))   # pyhook41's sibling modules (vp_dec_attn)

import tp2_route   # noqa: E402
import tp2_probe   # noqa: E402


def _ps(mod):
    tp2_route.patch_parallel_state(mod)
    tp2_probe.patch_group_coordinator(mod)
    tp2_probe.patch_torch_dist()


def _mm(mod):
    tp2_route.patch_multimem(mod)        # behaviour: prefill thread -> NCCL fallback via router
    tp2_probe.patch_multimem_probe(mod)  # check: nobody with the P flag reaches the symmetric buffer


_TARGETS = {
    "sglang.srt.distributed.parallel_state": _ps,
    "sglang.srt.distributed.bootstrap": tp2_route.patch_bootstrap,
    "sglang.srt.model_executor.runner.decode_cuda_graph_runner": tp2_probe.patch_decode_runner,
    "sglang.srt.managers.scheduler": tp2_probe.patch_scheduler,
    # v3 (design 13): process-global communication resources outside GroupCoordinator
    "sglang.srt.distributed.device_communicators.triton_symm_mem_ag": _mm,
    "sglang.srt.layers.flashinfer_comm_fusion": tp2_probe.patch_fi_fusion,
    "sglang.srt.layers.sampler": tp2_probe.patch_sampler,
}


class _Loader(importlib.abc.Loader):
    def __init__(self, inner, fn):
        self.inner, self.fn = inner, fn

    def create_module(self, spec):
        return self.inner.create_module(spec)

    def exec_module(self, module):
        self.inner.exec_module(module)
        try:
            self.fn(module)
        except Exception as e:
            print(f"[vp_tp2] patch of {module.__name__} failed: {e!r}", file=sys.stderr, flush=True)
            raise


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        # pyhook41 hooks some of the same modules (scheduler): take the spec the REST of the chain returns (its loader
        # wrappers included) and wrap that loader, so both patches run (pyhook41's first, then ours)
        fn = _TARGETS.get(name)
        if fn is None:
            return None
        spec = None
        for f in list(sys.meta_path):
            if f is self or not hasattr(f, "find_spec"):
                continue
            spec = f.find_spec(name, path, target)
            if spec is not None:
                break
        if spec is not None and spec.loader is not None:
            spec.loader = _Loader(spec.loader, fn)
        return spec


_FINDER = _Finder()
sys.meta_path.insert(0, _FINDER)

_PH41T = os.path.join(_HERE, "ph41tb.py")   # pyhook47
_g41 = {"__file__": _PH41T, "__name__": "sitecustomize_ph41t", "__builtins__": __builtins__}
with open(_PH41T) as _f:
    exec(compile(_f.read(), _PH41T, "exec"), _g41)
tp2_probe.G41 = _g41
if os.environ.get("VP_BWA") == "1":   # pyhook47: BWA layer (its finder goes in front of ph41tb's; ours is put back in front below)
    import bwa_tp2   # noqa: E402
    bwa_tp2.install(_g41)
# ph41t inserted its own finders at the front: put ours back in front so it sees every target first
sys.meta_path.remove(_FINDER)
sys.meta_path.insert(0, _FINDER)
