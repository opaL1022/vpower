"""pyhook46 tp2_route -- TP2 same-GPU PD (pd/MULTIGPU_P2_DESIGN.md 1.1, 1.2, 1.4). Imported by pyhook46/sitecustomize.py and by
the generated ph41t.py (as `_t2`). With tp_size == 1 or without --enable-pdmux nothing here changes SGLang's behaviour.

1.1  thread-local pdmux flag: parallel_state.set_pdmux_status / get_tp_group get new code objects (in place, so every module that
     imported them by name -- multiplexing_mixin, pyhook41's `set_status = mod.set_pdmux_status`, layers/communicator.py ... --
     runs the new code). The module global _ENABLE_PDMUX_P_TP is never written again (checked by tp2_probe).
1.2  router: after initialize_model_parallel (called by name from distributed/bootstrap.py, so bootstrap's global is patched),
     if a duplicated prefill TP group exists and tp > 1, _TP and every alias that is the same object (_ATTN_TP, _MOE_TP,
     _MOE_EP) become one router object R; every attribute of R is read from the P group when the calling thread's flag is
     set, else from the real TP (decode) group. get_tp_group() returns R.
1.4  cross-rank agreement (scheduler thread only, gloo cpu group of the real TP group):
       tick()          once per loop iteration: rank 0's perf_counter becomes this iteration's shared clock (now())
       stamp(queue)    requests without _vp_t0 get the current shared clock (decision time stamp; wait_queue_entry_time untouched)
       agree(b)        AND over ranks of a local boolean (event-type decisions: both ranks done)
       agree_min(n)    MIN over ranks of a local int (deferred-free ready-prefix length)
     Each call is timed; tp2_probe reports per-iteration cost. With tp == 1 they return the local value (pyhook41 behaviour).
"""
import os
import sys
import threading
import time

_tl = threading.local()
ST = {"tp": 1, "cpu": None, "rank": 0, "now": None, "router": None, "D": None, "P": None,
      # per-iteration agreement cost: current iteration accumulators and totals since the last report
      "it_us": 0.0, "it_n": 0, "iters": 0, "hist": [], "calls": 0, "t_tick": None, "it_wall": []}


def is_p():
    return getattr(_tl, "p", False)


def set_p(v):
    prev = getattr(_tl, "p", False)
    _tl.p = bool(v)
    return prev


def log(msg):
    print(f"[vp_tp2 r{ST['rank']}] {msg}", file=sys.stderr, flush=True)


# ---------------------------------------------------------------- 1.1 thread-local flag (code objects swapped in place)
_SRC_11 = '''
def _vp_new_set_pdmux_status(enable_prefill_multiplexing):
    _vp_t2.set_p(enable_prefill_multiplexing)


def _vp_new_get_tp_group():
    if _vp_t2.ST["router"] is not None:
        return _vp_t2.ST["router"]
    if _vp_t2.is_p() and _PDMUX_PREFILL_TP_GROUP is not None:
        return _PDMUX_PREFILL_TP_GROUP
    assert _TP is not None, "tensor model parallel group is not initialized"
    return _TP
'''


def patch_parallel_state(ps):
    ps._vp_t2 = sys.modules[__name__]
    exec(compile(_SRC_11, "<pyhook46 tp2_route 1.1>", "exec"), ps.__dict__)
    ps.set_pdmux_status.__code__ = ps._vp_new_set_pdmux_status.__code__
    ps.get_tp_group.__code__ = ps._vp_new_get_tp_group.__code__
    ST["ps"] = ps
    log("parallel_state.set_pdmux_status / get_tp_group: thread-local flag (code objects swapped)")


# ---------------------------------------------------------------- 1.2 router
def _make_router(GC, D, P):
    class _Router(GC):
        def __init__(self):   # never call GroupCoordinator.__init__
            pass

        def __getattribute__(self, name):
            return getattr(P if getattr(_tl, "p", False) else D, name)

        def __setattr__(self, name, value):
            setattr(P if getattr(_tl, "p", False) else D, name, value)

        def __repr__(self):
            return f"<vp_tp2 router {D.unique_name}|{P.unique_name}>"
    return _Router()


def install_router():
    ps = ST.get("ps")
    if ps is None:
        return
    D = ps._TP; P = getattr(ps, "_PDMUX_PREFILL_TP_GROUP", None)
    ST["tp"] = int(getattr(D, "world_size", 1) or 1) if D is not None else 1
    ST["rank"] = int(getattr(D, "rank_in_group", 0) or 0) if D is not None else 0
    if D is not None:
        ST["cpu"] = D.cpu_group
    if P is None or ST["tp"] <= 1:
        log(f"router not installed (tp {ST['tp']}, prefill group {'yes' if P is not None else 'no'})")
        return
    R = _make_router(ps.GroupCoordinator, D, P)
    ST["router"] = R; ST["D"] = D; ST["P"] = P
    aliased = []
    for nm in ("_TP", "_ATTN_TP", "_MOE_TP", "_MOE_EP"):
        if getattr(ps, nm, None) is D:
            setattr(ps, nm, R); aliased.append(nm)
    log(f"router installed: {aliased} -> R (decode {D.unique_name}, prefill {P.unique_name}); tp {ST['tp']} rank {ST['rank']}")


def patch_bootstrap(bs):
    orig = bs.initialize_model_parallel

    def initialize_model_parallel(*a, **k):
        r = orig(*a, **k)
        install_router()
        return r
    bs.initialize_model_parallel = initialize_model_parallel
    ps = ST.get("ps")
    if ps is not None:
        ps.initialize_model_parallel = initialize_model_parallel
    log("bootstrap.initialize_model_parallel wrapped (router after the groups are built)")


# ---------------------------------------------------------------- 1.4 agreement
def _coll(vals, op_min=True):
    import torch
    import torch.distributed as dist
    t0 = time.perf_counter()
    x = torch.tensor(vals, dtype=torch.float64)
    dist.all_reduce(x, op=dist.ReduceOp.MIN if op_min else dist.ReduceOp.MAX, group=ST["cpu"])
    dt = (time.perf_counter() - t0) * 1e6
    ST["it_us"] += dt; ST["it_n"] += 1; ST["calls"] += 1
    return x.tolist()


def tick():
    """start of a scheduler loop iteration: close the previous iteration's cost record, agree on the shared clock"""
    t = time.perf_counter()
    if ST["t_tick"] is not None:
        ST["hist"].append((ST["it_us"], ST["it_n"], (t - ST["t_tick"]) * 1e6))
    ST["t_tick"] = t
    ST["it_us"] = 0.0; ST["it_n"] = 0; ST["iters"] += 1
    if ST["tp"] <= 1 or ST["cpu"] is None:
        ST["now"] = None
        return
    v = t if ST["rank"] == 0 else float("inf")
    ST["now"] = _coll([v])[0]


def now():
    v = ST["now"]
    return time.perf_counter() if v is None else v


def stamp(queue):
    if ST["now"] is None:
        return
    v = ST["now"]
    for q in queue:
        if not hasattr(q, "_vp_t0"):
            q._vp_t0 = v


def t0(q, default=0.0):
    if ST["now"] is None:   # tp 1: pyhook41's own time stamp
        try:
            return q.time_stats.wait_queue_entry_time or default
        except Exception:
            return default
    return getattr(q, "_vp_t0", default)


def agree(b):
    b = bool(b)
    if ST["tp"] <= 1 or ST["cpu"] is None:
        return b
    return _coll([1.0 if b else 0.0])[0] > 0.5


def agree_min(n):
    if ST["tp"] <= 1 or ST["cpu"] is None:
        return n
    return int(_coll([float(n)])[0])


def forbid_tp(cond, what):
    if cond and ST["tp"] > 1:
        raise RuntimeError(f"pyhook46: {what} is not supported with tp > 1 (rank-local decision)")


def take_hist():
    h = ST["hist"]; ST["hist"] = []
    return h


# ---------------------------------------------------------------- process-global comm resources (design 12-13)
SHARED = {"multimem_p_bypass": 0, "multimem_d": 0}


def patch_multimem(mod):
    """triton_symm_mem_ag.MultimemAllGatherer (logits all-gather) owns ONE symmetric buffer per instance, rendezvoused on the
    TP group of whichever thread calls it first, and skips its entry barrier. The prefill thread must never use it (977065:
    concurrent P/D use gave a rank-divergent first token). On the prefill thread it takes SGLang's own NCCL fallback
    (tensor_model_parallel_all_gather -> get_tp_group() -> router -> prefill group); the decode thread is unchanged. With
    tp 1 or no router (mixed arms) is_p() is always False, so mixed is untouched."""
    cls = getattr(mod, "MultimemAllGatherer", None)
    if cls is None:
        return
    o = cls.__call__

    def __call__(self, x, _o=o):
        if is_p():
            SHARED["multimem_p_bypass"] += 1
            from sglang.srt.distributed import tensor_model_parallel_all_gather
            return tensor_model_parallel_all_gather(x, dim=-1)
        SHARED["multimem_d"] += 1
        return _o(self, x)
    cls.__call__ = __call__
    print(f"[vp_tp2 r{ST['rank']}] MultimemAllGatherer: prefill thread -> NCCL fallback via router", file=sys.stderr, flush=True)
