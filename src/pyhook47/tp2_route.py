"""pyhook47 tp2_route = pyhook46 tp2_route + the agreed BWA rung (pd/MULTIGPU_P2_DESIGN.md 43): snap() carries one more entry in
its single gloo MIN -- rank 0's requested hook-ladder index (other ranks: inf) -- and after the reduce every rank applies the
agreed index through the registered callback (RG["apply"]) on the main thread, in the same iteration. No new collective.
--- pyhook46 docstring follows ---
pyhook46 tp2_route -- TP2 same-GPU PD (pd/MULTIGPU_P2_DESIGN.md 1.1, 1.2, 1.4). Imported by pyhook46/sitecustomize.py and by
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
      "it_us": 0.0, "it_n": 0, "iters": 0, "hist": [], "calls": 0, "t_tick": None, "it_wall": [], "wd": []}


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
    _install_dcap(ps)


# ---------------------------------------------------------------- P2 section 50: D-group custom all-reduce grid cap
# VP_TP2_D_CA_MAXBLK=<n>|auto (default unset = OFF, nothing below is installed). Caps the grid of EVERY custom all-reduce v2
# kernel of the decode TP group ("tp"; VP_TP2_D_CA_GROUPS=comma list to change) at construction time:
#   1shot_push  grid = num_push_blocks (the push counter array; fixed at construction, "not tunable" afterwards) -> max_push_blocks
#   1shot_pull / 2shot_pull grid = pull-plane semaphore rows (num_pull_blocks, 64 on sm90)             -> max_pull_blocks
#   2shot_pull multicast grid = min(num_mc_blocks, pull blocks) (None on sm90 world 2)                 -> bounded by the pull cap
# All of them spin on the peer rank (push: Lamport poll; pull: per-block semaphore barrier), so all are capped.
# auto = num_SMs - B, B = min(NCCL_MAX_CTAS, NCCL_MAX_NCHANNELS) of the ones set (NCCL 2.29.7 graph/connect.cc: comm->nChannels =
# min(ncclMaxNchannels(), config.maxCTAs); kernel grid = popcount(plan channelMask) <= nChannels for collectives).
# Rule (design section 50): D's largest spinning grid + P's largest NCCL grid <= num_SMs on every rank.
# If the D group's CA is not CustomAllReduceV2 (cap not applied) its ca_comm is set to None: D all-reduces go to NCCL (<= B CTAs).
DCAP = {"group": None, "wrapped": False, "logged": set()}


def _dcap_groups():
    return [g.strip() for g in os.environ.get("VP_TP2_D_CA_GROUPS", "tp").split(",") if g.strip()]


def _dcap_nccl_bound():
    vals = []
    for k in ("NCCL_MAX_CTAS", "NCCL_MAX_NCHANNELS"):
        v = os.environ.get(k, "").strip()
        if v:
            iv = int(v)
            if iv > 0:   # NCCL ignores <= 0 (MAX_CTAS: "too low, leaving it"; MAX_NCHANNELS: set to 1) -- refuse to guess
                vals.append(iv)
            else:
                raise RuntimeError(f"pyhook47 dcap: {k}={v} is not a usable NCCL CTA bound")
    return min(vals) if vals else None


def _dcap_value(num_sms):
    spec = os.environ.get("VP_TP2_D_CA_MAXBLK", "").strip()
    if spec == "auto":
        b = _dcap_nccl_bound()
        if b is None:
            raise RuntimeError("pyhook47 dcap: VP_TP2_D_CA_MAXBLK=auto needs NCCL_MAX_CTAS (or NCCL_MAX_NCHANNELS) in the env")
        cap = num_sms - b
    else:
        cap = int(spec); b = _dcap_nccl_bound()
    if cap < 4 or cap > num_sms:
        raise RuntimeError(f"pyhook47 dcap: cap {cap} outside [4, {num_sms}] (spec {spec!r}, NCCL bound {b})")
    if b is not None and cap + b > num_sms:
        print(f"[vp_tp2 r{_dcap_rank()}] dcap WARNING: cap {cap} + NCCL bound {b} > {num_sms} SMs: the residency rule does NOT hold",
              file=sys.stderr, flush=True)
    if b is None:
        print(f"[vp_tp2 r{_dcap_rank()}] dcap WARNING: numeric cap {cap} with no NCCL_MAX_CTAS / NCCL_MAX_NCHANNELS: the P NCCL grid is "
              f"NCCL's own channel count (24 on 2x H100 NVLink), not bounded by env", file=sys.stderr, flush=True)
    return cap, b


def _dcap_rank():
    try:
        import torch.distributed as dist
        return dist.get_rank()
    except Exception:
        return ST["rank"]


def _dcap_wrap_ca_v2():
    if DCAP["wrapped"]:
        return
    from sglang.srt.distributed.device_communicators import custom_all_reduce_v2 as m
    cls = m.CustomAllReduceV2
    o = cls.__init__

    def __init__(self, group, device, *a, _o=o, **k):
        self._vp_dcap = None
        if DCAP["group"] in _dcap_groups():
            import torch
            nsm = torch.cuda.get_device_properties(device).multi_processor_count
            cap, b = _dcap_value(nsm)
            mpb = k.get("max_push_blocks")
            k["max_push_blocks"] = cap if mpb is None else min(int(mpb), cap)
            mlb = k.get("max_pull_blocks")
            if mlb != 0:   # 0 = push-only instance: keep
                k["max_pull_blocks"] = cap if mlb is None else min(int(mlb), cap)
            self._vp_dcap = (cap, b, nsm, DCAP["group"])
        _o(self, group, device, *a, **k)
    cls.__init__ = __init__
    DCAP["wrapped"] = True


def _dcap_check(gc, name):
    """after GroupCoordinator.__init__ of a targeted group: read the grids back from the built objects, log once, refuse mismatches"""
    if name not in _dcap_groups() or int(getattr(gc, "world_size", 1) or 1) <= 1:
        return
    r = _dcap_rank()
    ca = getattr(gc, "ca_comm", None)
    tag = f"[vp_tp2 r{r}] dcap group {name}:"
    if ca is None:
        print(f"{tag} no custom all-reduce on this group (nothing to cap; all-reduce = NCCL, grid <= NCCL bound)", file=sys.stderr, flush=True)
        return
    meta = getattr(ca, "_vp_dcap", None)
    if type(ca).__name__ != "CustomAllReduceV2" or meta is None:
        gc.ca_comm = None
        print(f"{tag} custom all-reduce is {type(ca).__name__} (grid NOT capped by this hook) -> FORCED OFF: every D all-reduce "
              f"size goes to NCCL", file=sys.stderr, flush=True)
        return
    cap, b, nsm, _ = meta
    if getattr(ca, "disabled", True):
        print(f"{tag} CustomAllReduceV2 disabled by SGLang (nothing to cap)", file=sys.stderr, flush=True)
        return
    cfg = ca.config
    push = int(ca._push_counter.shape[0])   # PushPlane num_blocks = counter rows = the 1shot_push launch grid
    pull = int(cfg.num_pull_blocks) if ca.pull_enabled else 0
    try:   # pull plane capacity as the C++ object sees it (grid = min(set_pull_blocks, capacity))
        if ca.pull_enabled:
            pull = min(pull, int(ca.obj.pull.num_blocks))
    except Exception as e:
        print(f"{tag} pull-plane readback failed ({e!r}); using config.num_pull_blocks", file=sys.stderr, flush=True)
    mc = cfg.num_mc_blocks
    mce = None if mc is None else min(int(mc), pull)
    bad = [x for x in (push, pull, mce) if x is not None and x > cap]
    if bad:
        raise RuntimeError(f"pyhook47 dcap: group {name} grids push {push} pull {pull} mc {mce} exceed cap {cap}")
    if (name, r) not in DCAP["logged"]:
        DCAP["logged"].add((name, r))
        g, e = cfg.graph, cfg.eager
        print(f"{tag} CA v2 grids capped: 1shot_push {push} | 1shot_pull/2shot_pull {pull} | mc {mce}  (cap {cap}, SMs {nsm}, "
              f"NCCL bound {b}, cap + bound = {cap + (b or 0)}; spec {os.environ.get('VP_TP2_D_CA_MAXBLK')}); thresholds graph push/pull1/pull2 "
              f"{g.one_shot_push_threshold}/{g.one_shot_pull_threshold}/{g.two_shot_pull_threshold} eager "
              f"{e.one_shot_push_threshold}/{e.one_shot_pull_threshold}/{e.two_shot_pull_threshold} B; max_size {ca.max_size} B",
              file=sys.stderr, flush=True)


def _install_dcap(ps):
    if not os.environ.get("VP_TP2_D_CA_MAXBLK", "").strip():
        return
    GC = ps.GroupCoordinator
    o = GC.__init__

    def __init__(self, *a, _o=o, **k):
        name = k.get("group_name", a[11] if len(a) > 11 else None) or "anonymous"
        prev = DCAP["group"]
        DCAP["group"] = name
        try:
            if name in _dcap_groups():
                _dcap_wrap_ca_v2()
            _o(self, *a, **k)
        finally:
            DCAP["group"] = prev
        _dcap_check(self, name)
    GC.__init__ = __init__
    log(f"dcap: GroupCoordinator.__init__ wrapped (VP_TP2_D_CA_MAXBLK={os.environ.get('VP_TP2_D_CA_MAXBLK')}, groups "
        f"{_dcap_groups()}, NCCL_MAX_CTAS={os.environ.get('NCCL_MAX_CTAS')}, NCCL_MAX_NCHANNELS={os.environ.get('NCCL_MAX_NCHANNELS')})")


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
    if os.environ.get("VP_TP2_P_NCCL") == "1":   # v5 (deadlock diagnosis arm B): the prefill group never uses custom all-reduce
        P.ca_comm = None
        log("prefill group custom all-reduce disabled (VP_TP2_P_NCCL=1): P all-reduce goes to pynccl / torch.distributed")
    if os.environ.get("VP_TP2_D_CA_MAXBLK", "").strip():
        pca = getattr(P, "ca_comm", None)
        if pca is not None and not getattr(pca, "disabled", True):
            log("WARNING dcap without VP_TP2_P_NCCL=1: the prefill group still uses custom all-reduce (grid = num SMs), so the "
                "CA-vs-CA cycle of 989904 is NOT removed by the D cap")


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


# ---------------------------------------------------------------- design 7: at most one agreement per iteration
SN = {"job": None, "mid0": None, "v": None, "dfr": 0}
_K = ("jd", "jdn", "jgpu", "jm", "mid")
# pyhook47 (P2 section 43): agreed BWA rung. req[0] = the hook-ladder index rank 0's controller asks for (written by the controller
# thread, read once per iteration by snap; other ranks' values are never sent); apply = callback(idx) run on the main thread of
# EVERY rank when the agreed index differs from the applied one; applied = last agreed index applied on this rank; changes = log
# of (iteration, index) (bounded; for the smoke's cross-rank comparison).
RG = {"req": [None], "apply": None, "applied": None, "changes": [], "n_apply": 0}


def agreeing():
    """True when snap() runs its gloo MIN (tp > 1 and a CPU group): the ONLY predicate that decides between the agreed rung path
    and pyhook45's direct apply (both snap and the BWA layer use it)."""
    return ST["tp"] > 1 and ST["cpu"] is not None


def register_rung(apply_fn):
    """BWA layer: register the rung-apply callback (import time, every rank)."""
    RG["apply"] = apply_fn


def request_rung(idx):
    """BWA controller (rank 0, any thread): ask for hook-ladder index idx; agreed and applied at the next snap. No gloo here."""
    RG["req"][0] = int(idx)


def _apply_agreed(a):
    if a == float("inf") or a < 0 or RG["apply"] is None:
        return
    a = int(a)
    if a != RG["applied"]:
        RG["apply"](a)
        RG["applied"] = a; RG["n_apply"] += 1
        RG["changes"].append((ST["iters"], a))
        if len(RG["changes"]) > 100000:
            del RG["changes"][:50000]
        log(f"bwa rung -> {a} at iteration {ST['iters']} (agreed)")


def _local(job, mid0):
    jd = bool(job is not None and job["done"].is_set())
    err = jd and "err" in job
    jdn = jd and not err
    jgpu = bool(jdn and job["ev"].query())
    jm = bool(jd and (err or job["ev"].query()))
    mid = bool(mid0 is not None and mid0["ev"].query())
    return {"jd": jd, "jdn": jdn, "jgpu": jgpu, "jm": jm, "mid": mid}


def snap(job, mid0, dfr_fn):
    """Loop top (replaces tick): close the cost record and, with tp > 1, agree in ONE gloo MIN on
    [rank0 clock, the in-flight job's done / done-no-error / GPU-done / mergeable flags, mid_q head ready, deferred-free ready
    prefix]. Every decision of this iteration reads this snapshot (sg / take_dfr); an event completing after the loop top is
    seen next iteration. With tp 1 nothing is agreed and sg / take_dfr read live (pyhook41 semantics)."""
    t = time.perf_counter()
    if ST["t_tick"] is not None:
        ST["hist"].append((ST["it_us"], ST["it_n"], (t - ST["t_tick"]) * 1e6))
    ST["t_tick"] = t
    ST["it_us"] = 0.0; ST["it_n"] = 0; ST["iters"] += 1
    SN["job"], SN["mid0"] = job, mid0
    if not agreeing():
        ST["now"] = None; SN["v"] = None
        return
    L = _local(job, mid0)
    # v4 (gate 4, coordinator 12-06): wait decomposition inside the same single MIN -- two more entries carry this rank's
    # arrival time (perf_counter = CLOCK_MONOTONIC, shared by processes on one node): MIN(-t_arr) -> the last arrival,
    # MIN(t_arr) -> the first. peer_late = last - own arrival (0 when this rank is last: waiting for the other rank);
    # post = return - last arrival (gloo round trip + GIL re-acquire + local wake-up, after both ranks are in).
    dfr = float(dfr_fn())
    rq = RG["req"][0]   # pyhook47: read the controller's slot ONCE (it may change while we are in here; next snap sees that)
    rv = float(rq) if (ST["rank"] == 0 and rq is not None) else float("inf")
    t_arr = time.perf_counter()
    vals = [t if ST["rank"] == 0 else float("inf")] + [1.0 if L[k] else 0.0 for k in _K] + [rv, dfr, -t_arr, t_arr]
    r = _coll(vals)
    t_ret = time.perf_counter()
    last = -r[-2]
    ST["wd"].append(((last - t_arr) * 1e6, (t_ret - last) * 1e6, 1 if last <= t_arr else 0, (t_arr - t) * 1e6))
    ST["now"] = r[0]
    SN["v"] = {k: r[1 + i] > 0.5 for i, k in enumerate(_K)}
    SN["dfr"] = int(r[-3])
    SN["rung"] = r[1 + len(_K)]
    _apply_agreed(SN["rung"])   # pyhook47: every rank applies the agreed rung here (main thread, this iteration)


def sg(kind, obj):
    """snapshot read: kind in jd / jdn / jgpu / jm for a job object, mid for the mid_q head. A different object than the one
    snapshotted (created / moved this iteration) reads False on every rank."""
    if SN["v"] is None:   # tp 1: live
        if obj is None:
            return False
        if kind == "mid":
            return bool(obj["ev"].query())
        return _local(obj, None)[kind]
    if kind == "mid":
        return SN["v"]["mid"] if obj is SN["mid0"] and obj is not None else False
    if obj is not None and obj is SN["job"]:
        return SN["v"][kind]
    if obj is not None and obj is SN["mid0"]:   # a mid chunk taken for merging: done without error, mergeable once its GPU work is done
        return SN["v"]["mid"] if kind in ("jm", "jgpu") else True
    return False


def take_dfr(dfr_fn):
    """deferred-free count for this iteration: the agreed snapshot value, once (tp 1: live)"""
    if SN["v"] is None:
        return dfr_fn()
    n = SN["dfr"]; SN["dfr"] = 0
    return n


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
        raise RuntimeError(f"pyhook47: {what} is not supported with tp > 1 (rank-local decision)")


def take_hist():
    h = ST["hist"]; ST["hist"] = []
    return h


def take_wd():
    """v4: per-agreement (peer_late_us, post_us, this_rank_last, pre_us) since the last call"""
    w = ST["wd"]; ST["wd"] = []
    return w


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
