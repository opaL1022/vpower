"""pyhook47 bwa_tp2 -- the BWA layer of src/pyhook45/sitecustomize.py (VP_BWA=1 block) on the TP2 same-GPU PD hook (pyhook46),
pd/MULTIGPU_P2_DESIGN.md 43 / 43.1. pyhook45 is not modified; this is a copy of its block with:
  - NO SM axis: the green-context streams, the extra prefill-graph captures (ModelRunner.init_cuda_graphs, capture-stream override),
    the SELFTEST / SMIDCHK probes and the rung stream swap in forward_batch_split_prefill are left out. VP_BWA_SMAXIS=1 and the
    SM rungs ("part", "pm@40") in VP_BWA_LADDER are refused (tp > 1: design 43 item 6; tp 1: the code is not here -- use pyhook45).
    Default ladder with VP_BWA_REVERSE=1: [Y1, Y2, Y4, pmoe, pm85, pm70, pm55, pm40], origin pmoe (= pyhook45 with SMAXIS unset).
  - rank awareness (decided at the first prefill call, when tp2_route knows the rank; at import every process looks like rank 0):
    the controller thread, the finished-request scan, the TTFT datagram socket (bind), the SLO file and the bwa / steplog / tref
    logs exist ONLY on rank 0. Other ranks start no thread, bind nothing, and stop recording completion events (nothing would
    drain them); the last decode event is kept for the decode-idle probe.
  - rung changes: with tp2_route.agreeing() (tp > 1 and a CPU group) the controller never applies a rung. It writes the requested
    HOOK-ladder index into tp2_route's slot (request_rung); tp2_route.snap carries it in its single gloo MIN (rank 0's value, inf
    elsewhere) and every rank applies the agreed index on its main thread in the same iteration through _apply (registered with
    register_rung). The controller-index -> hook-index conversion (L - 1 - ctrl.cur) stays on rank 0. The initial rung
    (VP_BWA_FIXED or the origin) is put into the slot at import, so the first snap applies it on every rank before any prefill.
    Without agreement (tp 1 / no CPU group) _request applies directly, exactly as pyhook45.
  - pacing (pace.Pacer from pyhook43, layer pacing at the attention breaks, host lead limit); every rank paces with the duty of the
    agreed rung. VP_BWA_MARK selects what the layer sleep is proportional to (P2 section 47):
      old  = pyhook45 exactly: k_mark at the prefill start and after each pace, k_pace_rel sleeps f * (now - mark). Under TP2 that
             interval contains the all-reduce wait for the peer, so the inter-rank skew is multiplied by f each layer (989646:
             duty 0.40 hangs). Negative control.
      own  (default) = W is this rank's own GPU time since the previous pace, all-reduces excluded: every PREFILL-thread
             GroupCoordinator.all_reduce (P flag of tp2_route set; captured into the breakable prefill graph pieces as well as
             eager calls) is bracketed by k_wstop / k_wstart on the current stream; the pace at a break sleeps f * W
             (pace47.Pacer47, VP_PACE47_LIB). The first paced break of each prefill resets (acc = 0, mark = now) instead of
             pacing. The pacer is allocated before the prefill graph capture (PrefillCudaGraphRunner.__init__) and lives for the
             whole process (its device pointers are baked into the graphs). With tp 1 there are no all-reduces and own = old
             apart from the first break of a prefill (old paces the segment since the prefill start, own does not).
install(g41) is called by pyhook47/sitecustomize.py after exec of ph41tb.py. Importing this module needs neither sglang nor CUDA.
"""
import collections
import importlib.abc
import json
import os
import sys
import threading
import time

import tp2_route as _t2

_PH43 = os.path.abspath(os.environ.get("VP_PH43_DIR") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pyhook43"))
if _PH43 not in sys.path:
    sys.path.append(_PH43)   # pace, bwa_tref live in pyhook43 (as pyhook45)

_g41 = {}
_B = {"pacer": None, "lead": collections.deque(), "calib": None, "pre_ptrs": set(), "rung": None, "ctrl": None,
      "lock": threading.Lock(), "q_dec": collections.deque(), "q_pre": collections.deque(), "q_lay": collections.deque(),
      "inflight_pre": 0, "inflight_dec": 0, "warned": set(),
      # pyhook47: rank gating
      "started": False, "meas": True, "last_dec_ev": None, "role": None, "n_req": 0}
NLAYERS = int(os.environ.get("VP_BWA_NLAYERS", "48"))   # Qwen3-30B-A3B
SMAXIS = os.environ.get("VP_BWA_SMAXIS") == "1"
PACE_AT = os.environ.get("VP_BWA_PACE", "layer")
LEAD_K = int(os.environ.get("VP_BWA_LEAD_K", "4"))
CALIB = os.environ.get("VP_BWA_CALIB", "0") == "1"
LADDER = ["pmoe", "pm85", "pm70", "pm55", "pm40"]
ORIGIN = 0
if os.environ.get("VP_BWA_LADDER"):
    LADDER = os.environ["VP_BWA_LADDER"].split(","); ORIGIN = LADDER.index(os.environ.get("VP_BWA_ORIGIN", "pmoe"))
REVERSE = os.environ.get("VP_BWA_REVERSE") == "1"
if REVERSE and not os.environ.get("VP_BWA_LADDER"):
    LADDER = ["Y1", "Y2", "Y4", "pmoe", "pm85", "pm70", "pm55", "pm40"]
    ORIGIN = LADDER.index("pmoe")
RUNG = {"pmoe": (None, 1.0), "pm85": (None, 0.85), "pm70": (None, 0.70), "pm55": (None, 0.55), "pm40": (None, 0.40),
        "Y1": (None, 1.0), "Y2": (None, 1.0), "Y4": (None, 1.0)}
YK = {"Y1": 1, "Y2": 2, "Y4": 4}
MARK = os.environ.get("VP_BWA_MARK", "own")
OWN = MARK == "own"
# own-mark all-reduce hook counters: prefill-thread all-reduces bracketed while capturing / eagerly, skipped (tp 1, CPU tensor,
# torch.compile tracing), decode-thread calls passed through untouched; captured paces refused (never expected)
_AR = {"installed": 0, "cap": 0, "eager": 0, "skip": 0, "dec": 0, "pace_cap": 0, "n_pre": 0}


def _log(msg):
    print(f"[vp_bwa r{_t2.ST['rank']}] {msg}", file=sys.stderr, flush=True)


def _check_config():
    if SMAXIS:
        raise RuntimeError("pyhook47: VP_BWA_SMAXIS=1 is not supported -- the SM axis (pm@40 green context + its own prefill graph) "
                           "is not ported to TP2 (pd/MULTIGPU_P2_DESIGN.md 43 item 6 / 43.1); with tp > 1 it would need per-rank "
                           "side checks and an untested prefill-group NCCL inside a 40-SM green context. Unset it (tp 1: use pyhook45).")
    if MARK not in ("own", "old"):
        raise RuntimeError(f"pyhook47: VP_BWA_MARK={MARK!r} (own | old)")
    if OWN and CALIB:
        raise RuntimeError("pyhook47: VP_BWA_MARK=own with VP_BWA_CALIB=1 is not implemented (the calibrated kernels measure the "
                           "old interval); use VP_BWA_MARK=old or unset VP_BWA_CALIB")
    if OWN and PACE_AT != "layer":
        raise RuntimeError(f"pyhook47: VP_BWA_MARK=own needs VP_BWA_PACE=layer (got {PACE_AT!r}); use VP_BWA_MARK=old")
    bad = [r for r in LADDER if r not in RUNG]
    if bad:
        raise RuntimeError(f"pyhook47: ladder rungs {bad} are not supported (no SM axis; known rungs {sorted(RUNG)})")


_PLOCK = threading.Lock()


def _pacer():
    """ONE pacer per process (own: the graph nodes hold its device pointers, so it must never be replaced; created under a lock
    because the main thread (_apply / prefill graph capture) and the prefill worker can both get here first)."""
    if _B["pacer"] is None:
        with _PLOCK:
            if _B["pacer"] is None:
                if OWN:
                    from pace47 import Pacer47
                    _B["pacer"] = Pacer47(4)
                    _log(f"pacer ready (own mark, {os.environ.get('VP_PACE47_LIB')})")
                else:
                    from pace import Pacer
                    _B["pacer"] = Pacer(4)
                    _log(f"pacer ready ({os.environ.get('VP_PACE_LIB')})")
    return _B["pacer"]


def _is_prefill_stream():
    import torch
    if not _B["pre_ptrs"]:
        try:
            import sglang.srt.multiplex.pdmux_context as pc
            _B["pre_ptrs"] = {g[0].cuda_stream for g in pc.STREAM_GROUPS}
        except Exception:
            return False
    return torch.cuda.current_stream().cuda_stream in _B["pre_ptrs"]


def _apply(idx):
    """set the rung: pacer duty (slots 0 / 1) + decode-yield k. tp > 1: called ONLY by tp2_route.snap on the main thread with the
    agreed index (same value, same iteration on every rank). tp 1: called by the controller thread (pyhook45)."""
    nm = LADDER[idx]; _gc, duty = RUNG[nm]; P = _pacer()
    if CALIB:
        if _B["calib"] is None:
            from pace import Calib
            _B["calib"] = Calib(P, 0)
        _B["calib"].set_target(duty)
    else:
        P.set_rel(0, duty)
    P.set_rel(1, duty); _B["rung"] = idx
    _g41["_VP_YK"][0] = YK.get(nm, 0)   # decode-yield k of the rung (0 = no yield); read by ph41tb's yield condition


def _request(idx):
    """controller side: agreed path (tp > 1) -> write the slot only; otherwise apply directly (pyhook45)."""
    if _t2.agreeing():
        _B["n_req"] += 1
        _t2.request_rung(idx)
    elif idx != _B["rung"]:
        _apply(idx)


# ---- 1. pacing hooks (pyhook45, unchanged)
def _pace_wrap(fn, slot):
    def w(*a, **k):
        if not _is_prefill_stream():
            return fn(*a, **k)
        import torch
        s = torch.cuda.current_stream(); P = _pacer()
        P.mark(s, slot)
        out = fn(*a, **k)
        P.pace_rel(s, slot)
        return out
    return w


def _layer_ev(q):
    import torch
    if torch.cuda.is_current_stream_capturing():
        return
    ld = _B["lead"]
    if LEAD_K > 0 and len(ld) >= LEAD_K:
        ld[-LEAD_K].synchronize()
        while len(ld) > LEAD_K:
            ld.popleft()
    ev = torch.cuda.Event(enable_timing=True); ev.record(); ld.append(ev)
    prev = _B.get("lay_prev"); _B["lay_prev"] = ev
    if _B["meas"]:   # pyhook47: only the controller rank records layer progress (nothing drains it elsewhere)
        _B["q_lay"].append((ev, (int(q.shape[0]) if q is not None else 0) / NLAYERS, time.perf_counter(), prev, _B.get("cur_ntok", 0)))


def _layer_wrap(fn):
    def w(*a, **k):
        if not _is_prefill_stream():
            return fn(*a, **k)
        _layer_ev(a[1] if len(a) > 1 else k.get("q"))
        P = _pacer()
        if P.get(0) == 0:
            if OWN:
                _B["marked"] = False   # W keeps accumulating while unpaced: the next paced break must reset, not pace on it
            return fn(*a, **k)
        import torch
        s = torch.cuda.current_stream()
        if OWN:
            if torch.cuda.is_current_stream_capturing():   # breaks run eagerly at replay; a pace inside a graph is never wanted
                _AR["pace_cap"] += 1
                return fn(*a, **k)
            if _B.get("marked"):
                P.pace_own(s, 0)
            else:
                P.wreset(s, 0)
            _B["marked"] = True
            return fn(*a, **k)
        if CALIB:
            if _B.get("marked"):
                P.pace_rel2(s, 0)
            P.mark2(s, 0, acc_on=bool(_B.get("marked")))
        else:
            if _B.get("marked"):
                P.pace_rel(s, 0)
            P.mark(s, 0)
        _B["marked"] = True
        return fn(*a, **k)
    return w


def _p_triton(mod):
    mod.TritonRunnerCore.run = _pace_wrap(mod.TritonRunnerCore.run, 0)
    _log("TritonRunnerCore.run: prefill-stream calls paced (slot 0)")


def _p_fa3(mod):
    if PACE_AT == "layer":
        mod.FlashAttentionBackend.forward_extend = _layer_wrap(mod.FlashAttentionBackend.forward_extend)
        _log("FlashAttentionBackend.forward_extend: layer pacing at the eager attention breaks (slot 0; nothing launched at infinity)")
    else:
        mod.FlashAttentionBackend.forward_extend = _pace_wrap(mod.FlashAttentionBackend.forward_extend, 1)
        _log("FlashAttentionBackend.forward_extend: prefill-stream calls paced (slot 1)")


# ---- 3. completion timing
def _p_dec(mod):
    o = mod.DecodeCudaGraphRunner.execute

    def execute(self, forward_batch, *a, **k):
        import torch
        if not _B["meas"]:   # pyhook47: non-controller rank -- keep only the last decode event (decode-idle probe)
            out = o(self, forward_batch, *a, **k)
            _B["last_dec_ev"] = torch.cuda.Event(); _B["last_dec_ev"].record()
            return out
        bs = int(getattr(forward_batch, "batch_size", 0) or 0)
        if bs == 0 and "bs" not in _B["warned"]:
            _B["warned"].add("bs"); _log("WARNING: decode forward_batch.batch_size is 0/missing -> decode progress not counted")
        _B["inflight_dec"] += 1
        e0 = torch.cuda.Event(enable_timing=True); e0.record()
        out = o(self, forward_batch, *a, **k)
        ev = torch.cuda.Event(enable_timing=True); ev.record()
        _B["q_dec"].append((ev, bs, time.perf_counter(), e0))
        return out
    mod.DecodeCudaGraphRunner.execute = execute

    def _dec_idle():
        """True when the last recorded decode step has completed (the yield clock starts then; accounting only)."""
        if not _B["meas"]:
            e = _B["last_dec_ev"]
            return e is None or e.query()
        q = _B["q_dec"]
        try:
            return (not q) or q[-1][0].query()
        except IndexError:
            return True
    _g41["_VP_YK"][3] = _dec_idle
    _log("DecodeCudaGraphRunner.execute: completions timed (controller rank only)")


# ---- 3. prefill call: completion timing (no rung stream: SM axis not ported)
def _p_tp(mod):
    o = mod.TpModelWorker.forward_batch_split_prefill

    def fbsp(self, batch):
        import torch
        if not _B["started"]:
            _start()
        cur = torch.cuda.current_stream()
        ntok = int(getattr(batch, "extend_num_tokens", 0) or sum(getattr(batch, "extend_lens", None) or [0]))
        if ntok == 0 and "ntok" not in _B["warned"]:
            _B["warned"].add("ntok"); _log("WARNING: prefill extend_num_tokens / extend_lens is 0/missing")
        t0 = time.perf_counter()
        if _B["meas"]:
            _B["inflight_pre"] += 1
        _B["marked"] = False; _B["lead"].clear(); _B["lay_prev"] = None; _B["cur_ntok"] = ntok
        if OWN:
            _own_report()   # nothing launched: the first paced break of this prefill resets W on the GPU
        elif PACE_AT == "layer" and _pacer().get(0) != 0:
            (_pacer().mark2 if CALIB else _pacer().mark)(cur, 0); _B["marked"] = True
        out = o(self, batch)
        if _B["meas"]:
            ev = torch.cuda.Event(); ev.record(cur)
            _B["q_pre"].append((ev, ntok, t0))
        return out
    mod.TpModelWorker.forward_batch_split_prefill = fbsp
    _log("forward_batch_split_prefill: completion timing")


# ---- own mark (P2 section 47): stop / start W around every prefill-thread all-reduce
def _p_ps(mod):
    """GroupCoordinator.all_reduce is the user-facing entry of every tensor all-reduce (tensor_model_parallel_all_reduce ->
    get_tp_group() -> tp2_route router -> the P / D group's bound all_reduce, looked up on the class at call time); every backend
    (custom AR 'ca', pynccl in place, symmetric pynccl, FlashInfer standalone AR) is chosen INSIDE it. The prefill thread is
    identified by tp2_route's thread-local P flag (set on the prefill worker and around PrefillCudaGraphRunner.__init__ / capture,
    i.e. also while the breakable prefill graph is captured on the main thread); decode-thread calls (flag unset) are untouched.
    The stop / start kernels go on the current stream: the prefill stream when eager, the capture stream (= the prefill stream
    of the pdmux group, ph41tb VP_PGRAPH_GROUP) while capturing, so they become graph nodes right before / after the collective."""
    GC = mod.GroupCoordinator
    if getattr(GC, "_vp_own", False):
        return
    o = GC.all_reduce

    def all_reduce(self, input_, *a, **k):
        if not _t2.is_p():
            _AR["dec"] += 1
            return o(self, input_, *a, **k)
        import torch
        if self.world_size == 1 or getattr(input_, "is_cpu", False) or torch.compiler.is_compiling():
            _AR["skip"] += 1
            return o(self, input_, *a, **k)
        cap = torch.cuda.is_current_stream_capturing()
        P = _B["pacer"]
        if P is None:
            if cap:
                raise RuntimeError("pyhook47 own mark: prefill all-reduce captured before the pacer exists -- the graph would "
                                   "have no stop / start nodes (allocate it before capture; see _p_pcr)")
            P = _pacer()
        s = torch.cuda.current_stream()
        P.wstop(s, 0)
        out = o(self, input_, *a, **k)
        P.wstart(s, 0)
        _AR["cap" if cap else "eager"] += 1
        return out
    GC.all_reduce = all_reduce; GC._vp_own = True; _AR["installed"] += 1
    _log("GroupCoordinator.all_reduce: own mark -- prefill-thread (P flag) all-reduces bracketed by W stop / start kernels "
         "(captured and eager); decode thread untouched")


def _p_pcr(mod):
    """allocate the pacer (cudaHostAlloc / cudaMalloc) before the breakable prefill graph is captured: the stop / start nodes
    captured in it hold the device pointers of this one pacer."""
    cls = mod.PrefillCudaGraphRunner
    o = cls.__init__

    def __init__(self, *a, **k):
        _pacer()
        return o(self, *a, **k)
    cls.__init__ = __init__
    _log("PrefillCudaGraphRunner.__init__: pacer allocated before the prefill graph capture (own mark)")


def _own_report():
    """at prefill #1 / 10 / 100 / every 1000 (prefill worker; captures are done by #1). VP_BWA_MARK_DIAG=1 adds a synchronous
    device read of the invalid-W counter (off by default: no CUDA-touching probe on the serving path)."""
    _AR["n_pre"] += 1; n = _AR["n_pre"]
    if n in (1, 10, 100) or n % 1000 == 0:
        bad = "n/a"
        P = _B["pacer"]
        if os.environ.get("VP_BWA_MARK_DIAG") == "1" and P is not None and hasattr(P, "read_acc"):
            try:
                bad = P.read_acc()[1][0]
            except Exception as e:
                bad = repr(e)
        _log(f"own mark: all_reduce stop/start hooks hit capture={_AR['cap']} eager={_AR['eager']} installed={_AR['installed']} "
             f"(capture / (2 x {NLAYERS} layers) = {_AR['cap'] / (2 * NLAYERS):.2f} = captured prefill graph sizes), "
             f"skipped={_AR['skip']}, decode-thread passed={_AR['dec']}, paces refused in capture={_AR['pace_cap']}, "
             f"invalid-W paces={bad}, prefill #{n}")


def _p_rts(mod):
    """(pyhook45) the API server's created_time propagated to the scheduler (TTFT basis = API-server arrival). Measurement only."""
    C = getattr(mod, "APIServerReqTimeStats", None)
    if C is None or getattr(C, "_vp_ct", False):
        return
    o = C.__getstate__

    def gs(self):
        st = o(self)
        if getattr(self, "created_time", 0.0):
            st["created_time"] = self.created_time
        return st
    C.__getstate__ = gs; C._vp_ct = True
    _log("APIServerReqTimeStats: created_time propagated to the scheduler (TTFT basis = API-server arrival)")


def _tt_addr():
    import hashlib
    import tempfile
    p = os.path.join(tempfile.gettempdir(), "vptt.sock")
    if len(p) < 100:
        return p
    return "\0vptt_" + hashlib.sha1(os.environ.get("VP_BWA_LOG", "").encode()).hexdigest()[:16]


def _p_tm(mod):
    """(pyhook45) API-server TTFT per request over a local datagram socket to the scheduler hook (sender side, API server process;
    only rank 0's scheduler binds the receiving end). Measurement only."""
    TM = getattr(mod, "TokenizerManager", None)
    if TM is None or getattr(TM, "_vp_tt", False):
        return
    import socket
    o = TM._handle_batch_output
    sk = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM); sk.setblocking(False); addr = _tt_addr()

    async def h(self, recv_obj):
        pend = []
        try:
            for rid in recv_obj.rids:
                st = self.rid_to_state.get(rid, None)
                if st is not None and st.time_stats.first_token_time == 0.0:
                    pend.append((rid, st))
        except Exception:
            pend = []
        r = await o(self, recv_obj)
        for rid, st in pend:
            ts = st.time_stats
            if ts.first_token_time and ts.created_time:
                try:
                    sk.sendto(f"{rid} {(ts.first_token_time - ts.created_time) * 1e3:.3f}".encode(), addr)
                except OSError:
                    pass
        return r
    TM._handle_batch_output = h; TM._vp_tt = True
    _log(f"TokenizerManager: API-server TTFT sent per request to the scheduler hook ({addr!r})")


_TG = {"sglang.srt.layers.attention.flashattention_backend": _p_fa3,
       "sglang.srt.observability.req_time_stats": _p_rts,
       "sglang.srt.managers.tokenizer_manager": _p_tm,
       "sglang.srt.model_executor.runner.decode_cuda_graph_runner": _p_dec,
       "sglang.srt.managers.tp_worker": _p_tp}
if PACE_AT == "moe":
    _TG["sglang.srt.layers.moe.moe_runner.triton"] = _p_triton
if OWN:
    _TG["sglang.srt.distributed.parallel_state"] = _p_ps
    _TG["sglang.srt.model_executor.runner.prefill_cuda_graph_runner"] = _p_pcr


class _Ld(importlib.abc.Loader):
    def __init__(self, inner, fn):
        self.inner, self.fn = inner, fn

    def create_module(self, spec):
        return self.inner.create_module(spec)

    def exec_module(self, module):
        self.inner.exec_module(module)
        self.fn(module)


class _Fd(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        fn = _TG.get(name)
        if fn is None:
            return None
        i = sys.meta_path.index(self)
        for f in sys.meta_path[i + 1:]:
            fs = getattr(f, "find_spec", None)
            spec = fs(name, path, target) if fs else None
            if spec is not None:
                if spec.loader is not None:
                    spec.loader = _Ld(spec.loader, fn)
                return spec
        return None


# ---- controller
def _start():
    """first prefill call (prefill worker thread of each rank; tp2_route knows the rank by now). Rank 0 (or tp 1): build the
    controller and start its thread. Other ranks: no controller, no thread, stop recording completion events."""
    with _B["lock"]:
        if _B["started"]:
            return
        _B["started"] = True
        if _t2.ST["tp"] > 1 and _t2.ST["cpu"] is None:
            raise RuntimeError("pyhook47: tp > 1 without a CPU group -- the BWA rung cannot be agreed")
        if _t2.ST["rank"] != 0:
            _B["meas"] = False; _B["role"] = "follower"
            for q in ("q_lay", "q_pre", "q_dec"):
                _B[q].clear()
            _B["inflight_pre"] = 0; _B["inflight_dec"] = 0
            _log(f"rank {_t2.ST['rank']}: no controller (rank 0 decides; rung applied from the agreed snapshot), ladder {LADDER}")
            return
        _B["role"] = "controller"
        pd = os.environ.get("VP_BWA_CTRL_DIR")
        if pd:
            sys.path.insert(0, pd)
        fx = os.environ.get("VP_BWA_FIXED")
        if os.environ.get("VP_BWA_W") in ("X2", "X3", "X3L", "X4", "X5", "X5b", "M", "M2", "M2b", "M3"):
            if os.environ.get("VP_BWA_W") == "M3":
                from bwa_ctrl17 import M3 as X2
            elif os.environ.get("VP_BWA_W") == "M2b":
                from bwa_ctrl16 import M2b as X2
            elif os.environ.get("VP_BWA_W") == "M2":
                from bwa_ctrl15 import M2 as X2
            elif os.environ.get("VP_BWA_W") == "M":
                from bwa_ctrl14 import M as X2
            elif os.environ.get("VP_BWA_W") == "X5b":
                from bwa_ctrl13 import X5b as X2
            elif os.environ.get("VP_BWA_W") == "X5":
                from bwa_ctrl12 import X5 as X2
            elif os.environ.get("VP_BWA_W") == "X4":
                from bwa_ctrl11 import X4 as X2
            elif os.environ.get("VP_BWA_W") == "X3L":
                from bwa_ctrl10 import X3L as X2
            elif os.environ.get("VP_BWA_W") == "X3":
                from bwa_ctrl9 import X3 as X2
            else:
                from bwa_ctrl8 import X2
            ctrl = X2(len(LADDER), len(LADDER) - 1 - ORIGIN)
            for _df in range(1, 201):
                ctrl._tq(_df)
            _B["ctrl"] = ctrl; _B["x2"] = True
            for q in ("q_lay", "q_pre", "q_dec"):
                _B[q].clear()
            _B["inflight_pre"] = 0; _B["inflight_dec"] = 0
            _request(LADDER.index(fx) if fx else ORIGIN)
            threading.Thread(target=_loop, name="vp_bwa", daemon=True).start()
            _log(f"pacing at {PACE_AT}, lead k {LEAD_K}, SM axis off; controller {type(ctrl).__name__} (k {ctrl.k}, eps {ctrl.eps}, "
                 f"pmax_tech {ctrl.pmax_tech}, pop_cap {ctrl.pop_cap}), ladder {LADDER} origin {ORIGIN}, fixed {fx}, "
                 f"rung path {'agreed (tp ' + str(_t2.ST['tp']) + ')' if _t2.agreeing() else 'direct'}")
            return
        from bwa_ctrl import VERSIONS
        from bwa_ctrl6 import ES9

        class ES8n(ES9):
            def _changed(self, w): return self.lastw is None
        vfin = dict(VERSIONS.get("v5.1", VERSIONS["v5+lag"])); vfin.update(jump=1.2, seq=True, hk=6.0)
        ctrl = ES8n(len(LADDER), origin=ORIGIN, sig=float(os.environ.get("VP_BWA_SIG", "0.02")), eps=0.0005, wtol=0.0,
                    jlow=True, abort=os.environ.get("VP_BWA_ABORT", "B0"), dgate=(0 < ORIGIN < len(LADDER) - 1 and REVERSE), **vfin)
        _B["ctrl"] = ctrl
        for q in ("q_lay", "q_pre", "q_dec"):
            _B[q].clear()
        _B["inflight_pre"] = 0; _B["inflight_dec"] = 0
        _request(LADDER.index(fx) if fx else ctrl.setting((1.0, 1.0)))
        threading.Thread(target=_loop, name="vp_bwa", daemon=True).start()
        _log(f"pacing at {PACE_AT}, lead k {LEAD_K}, calib {CALIB}, SM axis off; controller ES9 (C2, dgate {_B['ctrl'].dgate}, weights "
             f"{os.environ.get('VP_BWA_W', 'eq')}, abort {os.environ.get('VP_BWA_ABORT', 'B0')}), ladder {LADDER} origin {ORIGIN}, fixed {fx}")


def _drain(q, t1, key=None, items=None, kind=None, t0s=None):
    n = 0; lat = []
    while q and q[0][0].query():
        e = q.popleft(); ev, k, t0 = e[0], e[1], e[2]; n += k; lat.append(t1 - t0)
        if t0s is not None:
            t0s.append(t0)
        if key:
            _B[key] -= 1
        if items is not None:
            if kind == "dec" and len(e) > 3:
                items.append((k, e[3].elapsed_time(ev)))
            elif kind == "lay" and len(e) > 4 and e[3] is not None:
                items.append((e[4], e[3].elapsed_time(ev)))
    return n, lat


def _loop():
    """controller thread (rank 0 only). pyhook45's _loop; the only change: rung changes go through _request (agreed path with
    tp > 1), and the rung logged / compared is the APPLIED one (_B["rung"], set on the main thread)."""
    assert _B["role"] == "controller"
    WIN = float(os.environ.get("VP_BWA_WIN_MS", "50")) / 1e3
    wmode = os.environ.get("VP_BWA_W", "eq"); fixed = bool(os.environ.get("VP_BWA_FIXED"))
    s_tpot = float(os.environ.get("VP_BWA_SLO_TPOT_MS", "50")) / 1e3; s_ttft = float(os.environ.get("VP_BWA_SLO_TTFT_MS", "1000")) / 1e3
    lf = open(os.environ["VP_BWA_LOG"], "a") if os.environ.get("VP_BWA_LOG") else None
    import math
    import statistics
    from bwa_tref import FillTable, RefTable, window_T
    ref = None
    FILL = os.environ.get("VP_BWA_TREF_MODE", "static") == "fill"
    try:
        ref = (FillTable.load(os.environ["VP_BWA_TREF"], float(os.environ.get("VP_BWA_TREF_ALPHA", "0.2"))) if FILL
               else RefTable.load(os.environ["VP_BWA_TREF"]))
        _log(f"reference table {os.environ['VP_BWA_TREF']}: decode bs {ref.dk[0]}..{ref.dk[-1]} ({len(ref.dk)}), "
             f"prefill ntok {ref.pk[0]}..{ref.pk[-1]} ({len(ref.pk)}), mode {'fill' if FILL else 'static'}")
    except Exception as e:
        _log(f"WARNING: no reference table ({e!r}): T is not formed, nothing observed")
    MINB = float(os.environ.get("VP_BWA_MIN_BUSY_MS", "5"))
    tfl = open(os.environ["VP_BWA_TREF_LOG"], "a", buffering=1) if os.environ.get("VP_BWA_TREF_LOG") else None
    sl = open(os.environ["VP_BWA_STEPLOG"], "a", buffering=1) if os.environ.get("VP_BWA_STEPLOG") else None

    class _YF(float):
        EV = collections.deque(maxlen=20000)

        def __add__(self, x):
            try:
                _YF.EV.append((time.perf_counter(), float(x)))
            except Exception:
                pass
            return _YF(float(self) + x)
    try:
        if sl:
            _g41["_VP_YK"][1] = _YF(_g41["_VP_YK"][1])
    except Exception as e:
        _log(f"WARNING: yield event log off ({e!r})")
    r_dec = r_pre = None; w = (1.0, 1.0); prev_cont = False; tl_ = time.perf_counter(); nwin = 0; nobs = 0
    DN = int(os.environ.get("VP_BWA_DN", "500")); H = 0.2; NW0 = 200
    RT = {}; fin_ttft = collections.deque(maxlen=DN); fin_tpot = collections.deque(maxlen=DN)
    POP = collections.deque(maxlen=4000)
    WS = {"warm": [], "a": None, "ema": None, "last_dec_t": None, "y_prev": 0.0, "bad_clock": 0}
    TTR = None; TT = {}
    try:
        import socket
        _a = _tt_addr()
        if not _a.startswith("\0") and os.path.exists(_a):
            os.unlink(_a)
        TTR = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM); TTR.bind(_a); TTR.setblocking(False)
        _log(f"TTFT channel bound ({_a!r})")
    except Exception as _e:
        TTR = None; _log(f"WARNING: TTFT channel off ({_e!r}); hook TTFT basis stays")
    SLOF = os.environ.get("VP_BWA_SLO_FILE")
    SLOL = []

    def _slo_l(L):
        import bisect
        xs = [x for x, _ in SLOL]; i = bisect.bisect_left(xs, L)
        if i <= 0: return SLOL[0][1]
        if i >= len(xs): return SLOL[-1][1]
        (x0, y0), (x1, y1) = SLOL[i - 1], SLOL[i]
        return y0 + (y1 - y0) * (L - x0) / (x1 - x0)

    class _TF(float):
        def __new__(cls, v, slo):
            o = float.__new__(cls, v); o.slo = slo; return o

        def __gt__(self, other):
            return float(self) > self.slo

    def _scan(now):
        sched = _g41["_VP_YK"][2]
        if sched is None:
            return [], 0.0
        try:
            rb = getattr(sched, "running_batch", None); reqs = list(getattr(rb, "reqs", None) or [])
            wq_list = list(getattr(sched, "waiting_queue", None) or [])
        except Exception:
            return [], 0.0
        seen = set(); new = []
        for r in reqs:
            rid = getattr(r, "rid", None) or id(r); seen.add(rid)
            n = len(getattr(r, "output_ids", None) or ())
            st = RT.get(rid)
            if st is None:
                ts = getattr(r, "time_stats", None)
                wq = float(getattr(ts, "wait_queue_entry_time", 0.0) or 0.0)
                pf = float(getattr(ts, "prefill_finished_time", 0.0) or 0.0)
                ct = float(getattr(ts, "created_time", 0.0) or 0.0)
                if wq > 0 and 0 < ct <= wq + 0.001 and wq - ct < 600:
                    WS["pre_ms"] = WS.get("pre_ms", 0.0) + (wq - ct) * 1e3; WS["pre_n"] = WS.get("pre_n", 0) + 1
                    wq = ct
                tf = pf if (wq > 0 and wq < pf <= now) else now - WIN / 2
                if wq > 0 and 0 < tf - wq < 600:
                    new.append((tf - wq) * 1e3)
                elif wq > 0:
                    WS["bad_clock"] += 1
                RT[rid] = [tf, n, now, (tf - wq) * 1e3 if (wq > 0 and 0 < tf - wq < 600) else None,
                           len(getattr(r, "origin_input_ids", None) or ())]
            else:
                st[1] = n; st[2] = now
        while TTR is not None:
            try:
                _m = TTR.recv(256).decode().split()
            except (BlockingIOError, OSError):
                break
            try:
                TT[_m[0]] = float(_m[1])
            except (IndexError, ValueError):
                pass
        for rid in list(TT):
            stt = RT.get(rid)
            if stt is not None:
                v = TT.pop(rid)
                if stt[3] is not None:
                    WS["tt_d"] = WS.get("tt_d", 0.0) + (v - stt[3]); WS["tt_n"] = WS.get("tt_n", 0) + 1
                stt[3] = v
        if len(TT) > 4000:
            TT.clear()
        for rid in [x for x in RT if x not in seen]:
            tf, n, tlast, ttft_, L_ = RT.pop(rid)
            if n > 1:
                fin_tpot.append((tlast - tf) * 1e3 / (n - 1))
                c_ = _B["ctrl"]
                if _B.get("x2") and ttft_ is not None and c_ is not None and (c_.i == c_.o or getattr(c_, "pop_any_rung", False)) and (
                        c_.probe is None or (getattr(c_, "pop_in_probe", False) and c_.cur == c_.i)):
                    POP.append((_TF(ttft_, _slo_l(L_)) if SLOL else ttft_, (tlast - tf) * 1e3 / (n - 1)))
                    if SLOL and WS.get("nL", 0) < 8:
                        WS["nL"] = WS.get("nL", 0) + 1; _log(f"per-length SLO: input length {L_} -> TTFT SLO {_slo_l(L_):.0f} ms, TTFT {ttft_:.1f} ms")
                    _B["popn"] = _B.get("popn", 0) + 1
        fin_ttft.extend(new)
        head = 0.0
        try:
            ws = [float(getattr(q.time_stats, "wait_queue_entry_time", 0.0) or 0.0) for q in wq_list]
            ws = [x for x in ws if 0 < x <= now]
            head = (now - min(ws)) * 1e3 if ws else 0.0
        except Exception:
            pass
        return new, head

    def _dens(xs, slo_ms):
        xs = list(xs)
        if not xs:
            return None
        k = sum(1 for x in xs if slo_ms / (1 + H) < x <= slo_ms)
        return (k + 1) / len(xs) / math.log(1 + H)

    def _weights(raw, T_now, ctrl):
        if wmode == "D":
            dv = _dens(fin_tpot, s_tpot * 1e3); dl = _dens(fin_ttft, s_ttft * 1e3)
            if dv is None or dl is None or ctrl is None or ctrl.ni == 0:
                return None
            return (dv / (ctrl.sv / ctrl.ni), dl / (ctrl.sl / ctrl.ni))
        if raw[0] is None or raw[1] is None:
            return None
        if WS["a"] is None:
            WS["warm"].append((raw[0], raw[1], T_now[0], T_now[1]))
            if len(WS["warm"]) < NW0:
                return tuple(statistics.mean(x[i] for x in WS["warm"]) for i in (0, 1))
            a = []
            for i in (0, 1):
                wv = [x[i] for x in WS["warm"]]; Tv = [x[2 + i] for x in WS["warm"]]
                sdw = statistics.pstdev([b - a_ for a_, b in zip(wv, wv[1:])]) / math.sqrt(2)
                sdT = statistics.pstdev([b - a_ for a_, b in zip(Tv, Tv[1:])]) / math.sqrt(2)
                r = statistics.mean(wv) * sdT / (3 * statistics.mean(Tv) * max(sdw, 1e-9))
                a.append(min(1.0, 2 * r * r / (1 + r * r)))
            WS["a"] = a; WS["ema"] = [statistics.mean(x[i] for x in WS["warm"]) for i in (0, 1)]
            _log(f"weight EMA from noise: alpha v {a[0]:.4f} (tau {1 / a[0]:.0f} windows), l {a[1]:.4f} (tau {1 / a[1]:.0f} windows)")
        for i in (0, 1):
            WS["ema"][i] = (1 - WS["a"][i]) * WS["ema"][i] + WS["a"][i] * raw[i]
        return tuple(WS["ema"])
    while True:
        time.sleep(max(0.0, tl_ + WIN - time.perf_counter()))
        t1 = time.perf_counter(); dt = t1 - tl_; tl_ = t1
        had_dec = _B["inflight_dec"] > 0; had_pre = _B["inflight_pre"] > 0
        di, li = [], []
        dts = []
        nd, ld = _drain(_B["q_dec"], t1, "inflight_dec", di, "dec", dts); _, lp = _drain(_B["q_pre"], t1, "inflight_pre")
        ycum = _g41["_VP_YK"][1]; yms = (ycum - WS["y_prev"]) * 1e3; WS["y_prev"] = ycum
        new_ttft, head = _scan(t1)
        gaps = []
        for x in dts:
            if WS["last_dec_t"] is not None and 0 < x - WS["last_dec_t"] < 0.25:
                gaps.append((x - WS["last_dec_t"]) * 1e3)
            WS["last_dec_t"] = x
        npf, _ = _drain(_B["q_lay"], t1, None, li, "lay")
        busy_dec = had_dec or nd > 0 or _B["inflight_dec"] > 0; busy_pre = had_pre or npf > 0 or _B["inflight_pre"] > 0
        cont = busy_dec and busy_pre
        wt = window_T(di, li, ref, MINB) if ref is not None else dict(tv=None, tl=None, bd=0.0, bp=0.0, miss_d=0, miss_p=0)
        if wt["tv"] is not None and yms > 0:
            wt["tv"] = wt["tv"] * wt["bd"] / (wt["bd"] + yms)
        tv = wt["tv"] if cont else None
        tl = wt["tl"] if cont else None
        if FILL and ref is not None and not cont:
            if di and not busy_pre:
                ref.update("dec", di)
            elif li and not busy_dec:
                ref.update("pre", li)
            if tfl and nwin % 1200 == 0:
                tfl.write(json.dumps(dict(t=t1, nwin=nwin, n_est=ref.n_est, n_upd=ref.n_upd, n_new=ref.n_new, **ref.snapshot())) + "\n")
        ye = []
        try:
            while _YF.EV:
                ye.append(_YF.EV.popleft())
        except (IndexError, NameError):
            pass
        rung = _B["rung"]   # applied rung (tp > 1: the agreed one, set on the main thread)
        if sl and (di or li or ye):
            sl.write(json.dumps(dict(t=t1, dt=dt, cont=cont, rung=LADDER[rung] if rung is not None else None,
                                     d=[(b, round(x, 4)) for b, x in di],
                                     l=[(n_, round(x, 4)) for n_, x in li], dl=[round(x, 6) for x in dts],
                                     ye=[(round(e_, 6), round(d_ * 1e3, 4)) for e_, d_ in ye])) + "\n")
        if wmode == "A" and cont and prev_cont and ld:
            w = (dt / max(1, len(ld)) / s_tpot, (sum(lp) / len(lp) / s_ttft) if lp else w[1])
        raw = ((statistics.mean(gaps) / 1e3 / s_tpot) if gaps else None,
               (statistics.mean(new_ttft) / 1e3 / s_ttft) if new_ttft else ((head / 1e3 / s_ttft) if head > 0 else None))
        ctrl_ = _B["ctrl"]
        if SLOF and nwin % 100 == 0 and not WS.get("slo_loaded") and os.path.exists(SLOF):
            try:
                _d = json.load(open(SLOF)); s_tpot = float(_d["tpot_ms"]) / 1e3; s_ttft = float(_d["ttft_ms"]) / 1e3
                if _d.get("ttft_L"):
                    SLOL[:] = sorted((float(x), float(y)) for x, y in _d["ttft_L"])
                WS["slo_loaded"] = True
                _log(f"SLO from {_d.get('src', 'this arm solo')}: TPOT {s_tpot * 1e3:.1f} ms, TTFT {s_ttft * 1e3:.0f} ms"
                     + (f", per length {[(int(x), round(y)) for x, y in SLOL]}" if SLOL else ""))
                _n0 = len(POP); POP.clear()
                if _B.get("ctrl") is not None:
                    _B["ctrl"].mark = _B.get("popn", 0)
                _log(f"evidence cleared at the SLO load: {_n0} requests dropped")
            except Exception as _e:
                WS["slo_loaded"] = True; _log(f"WARNING: SLO file {SLOF} unreadable ({_e!r}); keeping the env SLOs")
        if (wmode in ("A2", "D") and cont and prev_cont and tv is not None and tl is not None and ctrl_ is not None
                and ctrl_.cand is None and _B["rung"] == ctrl_.cur and WS.get("prev_rung") == _B["rung"]):
            nw = _weights(raw, (tv, tl), ctrl_)
            if nw is not None:
                w = nw
        if CALIB and _B["calib"] is not None:
            _B["calib"].update()
        if not fixed and _B.get("x2"):
            ctrl = _B["ctrl"]; L_ = len(LADDER)
            if getattr(ctrl, "pop_any_rung", False) and _B.get("pop_ep") != (ctrl.i, ctrl.resets):
                POP.clear(); _B["pop_ep"] = (ctrl.i, ctrl.resets)
            if getattr(ctrl, "pop_in_probe", False):
                ctrl.pop_total = _B.get("popn", 0)
            ctrl.observe(tv, tl, list(POP), s_tpot * 1e3, s_ttft * 1e3, rho=wt["bp"] / (dt * 1e3), head=head, gap=raw[0])
            nobs += 1
            nxt = L_ - 1 - ctrl.cur   # controller index -> hook-ladder index (rank 0 only; the hook index is what is agreed)
            if nxt != rung or _t2.agreeing():   # agreed path: rewrite the slot every window (a reverted, not yet applied request
                _request(nxt)                   # must not linger)
        elif not fixed and tv is not None and tl is not None:
            ctrl = _B["ctrl"]; ctrl.observe(w, tv, tl); nobs += 1
            nxt = ctrl.setting(w)
            if nxt != rung or _t2.agreeing():
                _request(nxt)
        prev_cont = cont; nwin += 1; WS["prev_rung"] = _B["rung"]
        if lf:
            lf.write(json.dumps(dict(t=t1, dt=dt, rung=LADDER[rung] if rung is not None else None, nd=nd, np=npf, cont=cont, tv=tv, tl=tl, w=w,
                                     bd=round(wt["bd"], 3), bp=round(wt["bp"], 3), Tv1=wt["tv"], Tl1=wt["tl"],
                                     miss=(wt["miss_d"], wt["miss_p"]), yms=round(yms, 3), raw=raw, nttft=len(new_ttft), pre=(round(WS.pop('pre_ms', 0.0) / max(1, WS.get('pre_n', 0)), 2), WS.pop('pre_n', 0)), tt=(round(WS.pop('tt_d', 0.0) / max(1, WS.get('tt_n', 0)), 2), WS.pop('tt_n', 0)),
                                     head=round(head, 1), B=round(_B["ctrl"].B, 5) if (_B["ctrl"] is not None and hasattr(_B["ctrl"], "B")) else None,
                                     **(dict(x=dict(i=_B["ctrl"].i, probe=_B["ctrl"].probe is not None, g=_B["ctrl"].guards,
                                                    blk=[_B["ctrl"].blk[-1], _B["ctrl"].blk[1]], r=_B["ctrl"].resets,
                                                    a=_B["ctrl"].accepts, np=len(POP), rho=round(wt["bp"] / (dt * 1e3), 3)),
                                             **(dict(xd=_B["ctrl"].dlog[:]) if getattr(_B["ctrl"], "dlog", None) else {}))
                                        if _B.get("x2") else {}))) + "\n")
            if _B.get("x2") and getattr(_B["ctrl"], "dlog", None):
                _B["ctrl"].dlog.clear()
            if nwin % 100 == 0:
                lf.flush()
                if sl:
                    sl.flush()
        if nwin % 6000 == 0:
            if _B.get("x2"):
                c_ = _B["ctrl"]; _log(f"X2: probes {c_.probes}, accepts {c_.accepts}, guards {c_.guards}, resets {c_.resets}, population {len(POP)}")
            _log(f"windows {nwin}, observed {nobs}, rung {LADDER[_B['rung']] if _B['rung'] is not None else None}, w {tuple(round(x, 3) for x in w)}, "
                 f"yield s {_g41['_VP_YK'][1]:.2f}, tracked requests {len(RT)}, finished {len(fin_tpot)}, bad clock {WS['bad_clock']}, "
                 f"rung requests {_B['n_req']}, agreed applies {_t2.RG['n_apply']}")


def install(g41, finder=True):
    """called once per process by pyhook47/sitecustomize.py after exec of ph41tb.py (g41 = its globals; needs _VP_YK).
    Registers the agreed-rung callback and seeds the slot with the initial rung (VP_BWA_FIXED or the origin): with tp > 1 the
    first snap applies it on every rank (rank 0's slot value; other ranks' slots are never sent). finder=False: no import hooks
    (offline simulation)."""
    _check_config()
    _g41.clear(); _g41.update({"_VP_YK": g41["_VP_YK"]})
    _t2.register_rung(_apply)
    fx = os.environ.get("VP_BWA_FIXED")
    _t2.RG["req"][0] = LADDER.index(fx) if fx else ORIGIN
    if finder:
        sys.meta_path.insert(0, _Fd())
        for nm, fn in _TG.items():   # a target imported before install (not expected) is patched now
            if nm in sys.modules and fn in (_p_ps, _p_pcr):
                fn(sys.modules[nm])
    _log(f"installed: ladder {LADDER} origin {ORIGIN} (initial request {_t2.RG['req'][0]}); controller on rank 0 only, rung agreed in "
         f"tp2_route.snap when tp > 1; layer mark {MARK}")
