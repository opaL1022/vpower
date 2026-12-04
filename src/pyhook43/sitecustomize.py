"""pyhook43 -- G3: the BWA controller in SGLang serving (pd/BWA_PLAN.md 7a; 2026-12-05). NOT yet run in serving.

Loads src/pyhook41/sitecustomize.py unchanged (exec of its source; pyhook41 is not modified), then, with VP_BWA=1 (requires
VP_PDMUX_PRIO + VP_PDMUX_ASYNC + VP_PDMUX_PGRAPH, i.e. the pdpriogo arm), adds:

 1. Pacing (bandwidth axis; duty cycle as the microbench pm85..pm40 rungs). VP_BWA_PACE selects where (MEASURE "G3 M1"):
    * "layer" (default): at each eager attention break of the prefill (FlashAttentionBackend.forward_extend on a prefill stream)
      launch k_pace_rel (sleep (now - mark) * f, i.e. the whole previous layer, graph piece included, gets duty 1/(1+f)) and then
      k_mark. Decided on the host at launch: at the unthrottled rung nothing is launched, so the overhead at infinity is 0.
      The prefill call marks once at entry so the first layer does not use a stale mark.
    * "moe": k_mark / k_pace_rel around TritonRunnerCore.run as graph nodes (the microbench form). M1 measured +1.11% at
      infinity (> 0.3%), so this needs a second, unpaced graph for the infinity rung; kept only for comparison.
 2. SM axis (VP_BWA_SMAXIS=1; 12-05 user decision 1): rungs "part" (prefill on 92 SMs) and "pm@40" (40 SMs, spread over both L2
    sides), placed by the per-node side check (sm_place.split; needs YS_LIB + VP_BWA_CTRL_DIR with yld_side / yld_place). After
    SGLang's own graphs, ModelRunner.init_cuda_graphs captures one more PrefillCudaGraphRunner per rung ON that rung's green-context
    stream (capture-stream override), logging memory and time; a graph captured elsewhere ignores the SM set (847812, M4), one
    captured on it honours it (M6 971857: replay smids 92/40 within the set, pm@40 2.58x slower than whole card). The prefill call of
    an SM rung swaps model_runner.prefill_cuda_graph_runner and runs on that stream (eager attention included).
    Host lead limit (decision 2): VP_BWA_LEAD_K (default 4) -- at each attention break the host waits until <= k-1 launched layers
    are unfinished, so a rung change reaches the GPU within k layers (M7: lag = k layers, overhead in noise for k >= 2).
    Duty calibration (decision 3): VP_BWA_CALIB=1 uses k_mark2 / k_pace_rel2 + pace.Calib (W/T); off by default (M8: biased at 0.85).
 3. Controller (thread, 10 ms windows): completions are timed with CUDA events (decode: DecodeCudaGraphRunner.execute, bs tokens;
    prefill: the split-prefill call, extend tokens). T_v / T_l = window token rate / single-side rate; single-side rates are EMAs over
    windows where only that side had work. Only windows where both sides had work are contention windows (observe()); weights:
    VP_BWA_W=eq -> (1, 1); VP_BWA_W=A -> (TPOT / VP_BWA_SLO_TPOT_MS, prefill latency / VP_BWA_SLO_TTFT_MS), updated only on clean
    contention windows (this and the previous window contended). Controller = bwa_ctrl5.ES8 with NoReset, jlow=True (C2),
    abort=VP_BWA_ABORT (default B0), eps 0.0005, VFIN (V51 + jump 1.2, seq, hk 6). Ladder without the SM axis:
    [pmoe, pm85, pm70, pm55, pm40], origin 0 (= unthrottled; index 0 = pressurer-best, n-1 = strongest victim protection).
    With VP_BWA_SMAXIS=1: [pm@64s, pm@92, pmoe, pm85, pm70, pm55, pm40, pm@40], origin 2. VP_BWA_FIXED=<rung> pins a rung.
 4. Log: VP_BWA_LOG (jsonl, one line per window) and stderr summaries.
Known gaps (to settle in the smoke): duty accuracy of "layer" pacing in serving; the rung's stream (SM axis) applies from the next
prefill call; allocator reuse across the green-context stream; green-context streams have the default (lowest) priority.
"""
import os
import sys

_PH41 = os.environ.get("VP_PH41_SITE") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pyhook41", "sitecustomize.py")
# pyhook41 imports its sibling modules (vp_dec_attn) by name: its directory must be importable (971922 crashed without it)
if os.path.dirname(os.path.abspath(_PH41)) not in sys.path:
    sys.path.append(os.path.dirname(os.path.abspath(_PH41)))
_g41 = {"__file__": _PH41, "__name__": "sitecustomize_ph41", "__builtins__": __builtins__}
with open(_PH41) as _f:
    exec(compile(_f.read(), _PH41, "exec"), _g41)

if os.environ.get("VP_BWA") == "1":
    import collections
    import importlib.abc
    import importlib.machinery
    import json
    import threading
    import time

    _B = {"pacer": None, "runners": {}, "cap_override": None, "lead": collections.deque(), "calib": None, "pre_ptrs": set(), "gcs": {}, "rung": None, "ctrl": None, "lock": threading.Lock(),
          "q_dec": collections.deque(), "q_pre": collections.deque(), "q_lay": collections.deque(), "inflight_pre": 0,
          "inflight_dec": 0, "warned": set()}
    NLAYERS = int(os.environ.get("VP_BWA_NLAYERS", "48"))   # Qwen3-30B-A3B
    SMAXIS = os.environ.get("VP_BWA_SMAXIS") == "1"
    PACE_AT = os.environ.get("VP_BWA_PACE", "layer")
    LEAD_K = int(os.environ.get("VP_BWA_LEAD_K", "4"))      # M7: lag = k layers (0.43 ms each at 2048 tok), overhead in noise for k >= 2
    CALIB = os.environ.get("VP_BWA_CALIB", "0") == "1"      # M8: W/T calibration; off by default (biased at duty 0.85, MEASURE G3 M8)
    # 12-05 user decision 1: two SM rungs, each with its own prefill graph captured on its green-context stream (M6)
    LADDER = ["part", "pmoe", "pm85", "pm70", "pm55", "pm40", "pm@40"] if SMAXIS else ["pmoe", "pm85", "pm70", "pm55", "pm40"]
    ORIGIN = 1 if SMAXIS else 0
    if os.environ.get("VP_BWA_LADDER"):   # 12-05 decision: rungs ordered by MEASURED pressurer speed T_l (fixed-rung runs), not by name
        LADDER = os.environ["VP_BWA_LADDER"].split(","); ORIGIN = LADDER.index(os.environ.get("VP_BWA_ORIGIN", "pmoe"))
    RUNG = {"part": ("part", 1.0), "pmoe": (None, 1.0), "pm85": (None, 0.85), "pm70": (None, 0.70),
            "pm55": (None, 0.55), "pm40": (None, 0.40), "pm@40": ("pm@40", 1.0)}

    def _log(msg):
        print(f"[vp_bwa] {msg}", file=sys.stderr, flush=True)

    def _pacer():
        if _B["pacer"] is None:
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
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
                _B["pre_ptrs"] |= {s.cuda_stream for s, _ in _B["gcs"].values()}
            except Exception:
                return False
        return torch.cuda.current_stream().cuda_stream in _B["pre_ptrs"]

    def _apply(idx):
        nm = LADDER[idx]; gc, duty = RUNG[nm]; P = _pacer()
        if CALIB:
            if _B["calib"] is None:
                from pace import Calib
                _B["calib"] = Calib(P, 0)
            _B["calib"].set_target(duty)
        else:
            P.set_rel(0, duty)
        P.set_rel(1, duty); _B["rung"] = idx

    def _gc_streams():
        """part / pm@40 green-context streams from the per-node side check (sm_place.split; 12-05 decision 1)."""
        if _B["gcs"] or not os.environ.get("VP_GC_LIB"):
            return _B["gcs"]
        import ctypes
        import torch
        pd = os.environ.get("VP_BWA_CTRL_DIR")
        if pd and pd not in sys.path:
            sys.path.insert(0, pd)
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import sm_place
        import yld_side
        try:
            side = yld_side.side_check(torch.device("cuda", torch.cuda.current_device()), lib=os.environ["YS_LIB"])
        except Exception as e:
            side = None; _log(f"side check failed ({e!r})")
        spl = sm_place.split(side)
        lib = ctypes.CDLL(os.environ["VP_GC_LIB"])
        A_ = (ctypes.c_int * len(spl["part"]))(*spl["part"]); B_ = (ctypes.c_int * len(spl["p40"]))(*spl["p40"])
        o = (ctypes.c_ulonglong * 2)(); nn = (ctypes.c_int * 2)()
        rc = lib.vp_gc_streams(A_, len(spl["part"]), B_, len(spl["p40"]), o, nn)
        if rc != 0:
            _log(f"vp_gc_streams rc {rc}: SM-axis rungs disabled"); return _B["gcs"]
        _B["gcs"]["part"] = (torch.cuda.ExternalStream(stream_ptr=o[0]), int(nn[0]))
        _B["gcs"]["pm@40"] = (torch.cuda.ExternalStream(stream_ptr=o[1]), int(nn[1]))
        _B["pre_ptrs"] = set()
        _log(f"green contexts part {nn[0]} SM groups {spl['part']}, pm@40 {nn[1]} SM groups {spl['p40']} (placement {spl['src']}, "
             f"p40 sides {spl['p40_sides']}, {spl['why']})")
        return _B["gcs"]

    def _tensors(x, depth=0):
        """all tensors reachable from a runner output (tensor / tuple / list / dict / object attributes)."""
        import torch
        if isinstance(x, torch.Tensor):
            return [x]
        if depth > 3 or x is None:
            return []
        if isinstance(x, (list, tuple)):
            return [t for v in x for t in _tensors(v, depth + 1)]
        if isinstance(x, dict):
            return [t for v in x.values() for t in _tensors(v, depth + 1)]
        if hasattr(x, "__dict__"):
            return [t for v in vars(x).values() for t in _tensors(v, depth + 1)]
        return []

    def _selftest_smid():
        """SM ids recorded by the probe nodes inside each runner's graphs (VP_BWA_SMIDCHK, validation only)."""
        import ctypes
        import torch
        torch.cuda.synchronize(); gstreams = _B["gcs"]
        if _B.get("smbuf"):
            lib = ctypes.CDLL(os.environ["VP_GC_LIB"]); out = {}
            for k, buf in _B["smbuf"].items():
                ids = set(buf.flatten().cpu().tolist()) - {-1}
                if k == "base":
                    out[k] = dict(n=len(ids), ok=len(ids) > 92)
                else:
                    b_ = (ctypes.c_int * 264)(); n = lib.vp_gc_smids(ctypes.c_ulonglong(gstreams[k][0].cuda_stream), b_, 264)
                    allowed = set(b_[i] for i in range(max(0, n)))
                    out[k] = dict(n=len(ids), allowed=len(allowed), ok=bool(ids) and ids <= allowed, outside=sorted(ids - allowed)[:8])
            _log("SELFTEST smid (probe nodes captured: %d): " % _B.get("smid_nodes", 0) + json.dumps(out))
        if os.environ.get("VP_BWA_SELFTEST_EXIT") == "1":
            _log("SELFTEST DONE -> exit")
            sys.stderr.flush(); os._exit(0)

    def _p_mr(mod):
        """after the normal graphs: one more prefill graph per SM rung, captured on that rung's green-context stream (M6: a graph
        honours a green context only if captured on it). All prefill runners share pyhook41's private prefill graph pool
        (breakable backend -> get_or_create_global_graph_memory_pool, patched to one handle); the pool handles are logged.
        The eager warm-up of each capture runs on the green-context stream and leaves its activations in the caching allocator's
        per-stream cache; torch.cuda.empty_cache() after the captures returns them (logged before / after).
        VP_BWA_SM_BS=<sizes>: capture only these token counts for the SM rungs (larger prefills of an SM rung run eager there)."""
        o = mod.ModelRunner.init_cuda_graphs

        def init_cuda_graphs(self, *a, **k):
            import torch
            if SMAXIS and os.environ.get("VP_BWA_SMIDCHK") == "1":
                _B["smbuf"] = {kk: torch.full((4 * 132,), -1, dtype=torch.int32, device="cuda") for kk in ("base", "part", "pm@40")}
            _B["capkey"] = "base"
            torch.cuda.synchronize(); fb0, _ = torch.cuda.mem_get_info()
            r = o(self, *a, **k)
            torch.cuda.synchronize(); fb1, _ = torch.cuda.mem_get_info()
            base = getattr(self, "prefill_cuda_graph_runner", None)
            _B["runners"][None] = base
            if not SMAXIS or base is None:
                _B["capkey"] = None
                return r
            _log(f"all graphs of SGLang (decode + whole-card prefill): {(fb0 - fb1) / 2**30:.2f} GiB")
            from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import PrefillCudaGraphRunner
            import sglang.srt.model_executor.runner.prefill_cuda_graph_runner as pcr
            sub = os.environ.get("VP_BWA_SM_BS")
            cfg = pcr.get_exec().graph.cuda_graph_config.prefill if sub else None
            old_bs = cfg.bs if cfg is not None else None
            for rung, (gs, nsm) in _gc_streams().items():
                torch.cuda.synchronize(); torch.cuda.empty_cache(); f0, _ = torch.cuda.mem_get_info(); t0 = time.perf_counter()   # 971970: part's figure included older cache
                _B["cap_override"] = gs; _B["capkey"] = rung
                if cfg is not None:
                    try:
                        cfg.bs = [int(x) for x in sub.split(",")]
                    except Exception as e:
                        _log(f"VP_BWA_SM_BS not applied ({e!r})"); cfg = None
                try:
                    _B["runners"][rung] = PrefillCudaGraphRunner(self)
                except Exception as e:
                    _log(f"capture of the {rung} prefill graph FAILED ({e!r}): rung disabled")
                finally:
                    _B["cap_override"] = None; _B["capkey"] = None
                    if cfg is not None:
                        cfg.bs = old_bs
                torch.cuda.synchronize(); f1, _ = torch.cuda.mem_get_info()
                torch.cuda.empty_cache(); f2, _ = torch.cuda.mem_get_info()
                rr = _B["runners"].get(rung)
                _log(f"prefill graph for {rung} ({nsm} SM): captured in {time.perf_counter() - t0:.1f} s, memory {(f0 - f1) / 2**30:.2f} GiB "
                     f"(after empty_cache {(f0 - f2) / 2**30:.2f} GiB), shapes {len(rr.backend._graphs) if rr is not None else 0}, "
                     f"pool shared with whole-card graph: {rr is not None and rr.backend._pool == base.backend._pool} ({base.backend._pool})")
            self.prefill_cuda_graph_runner = base
            if os.environ.get("VP_BWA_SELFTEST") == "1":
                _B["st_n"] = 0   # runtime self-test: see _p_pcr (971970: raw backend.replay() lacks the forward context)
            return r
        mod.ModelRunner.init_cuda_graphs = init_cuda_graphs
        _log("ModelRunner.init_cuda_graphs: + one prefill graph per SM rung" if SMAXIS else "ModelRunner.init_cuda_graphs: SM axis off")

    def _p_pcr(mod):
        og = mod.get_or_create_global_graph_capture_stream   # pyhook41's cap_stream (pdmux prefill stream)

        def cap_stream():
            return _B["cap_override"] if _B["cap_override"] is not None else og()
        mod.get_or_create_global_graph_capture_stream = cap_stream
        _log("prefill graph capture stream: overridable per SM rung")
        if os.environ.get("VP_BWA_SELFTEST") == "1":
            oe = mod.PrefillCudaGraphRunner.execute
            NST = int(os.environ.get("VP_BWA_SELFTEST_N", "6"))

            def execute(self, forward_batch, **kw):
                """VP_BWA_SELFTEST=1 (validation only): on the first NST real prefills run the same forward batch through
                whole-card -> part -> pm@40 -> whole-card runners (each on its own stream, ordered by wait_stream) and compare
                the outputs bit for bit; the KV writes are idempotent (same values, same slots). Also checks whether the
                whole-card output buffer was overwritten by the other runners' replays (shared pool)."""
                import torch
                if _B.get("st_n") is None or self is not _B["runners"].get(None) or _B["st_n"] >= NST:
                    return oe(self, forward_batch, **kw)
                _B["st_n"] += 1
                cur = torch.cuda.current_stream()
                def run(rn, st_):
                    if st_ is None:
                        o_ = oe(rn, forward_batch, **kw)
                    else:
                        st_.wait_stream(cur)
                        with torch.cuda.stream(st_):
                            o_ = oe(rn, forward_batch, **kw)
                        cur.wait_stream(st_)
                    torch.cuda.synchronize()
                    return o_, [t.detach().clone() for t in _tensors(o_)]
                def same(a, b): return len(a) == len(b) and all(x.shape == y.shape and torch.equal(x, y) for x, y in zip(a, b))
                try:
                    ob, ref = run(self, None)
                    live0 = _tensors(ob)
                    row = {"call": _B["st_n"], "ntok": int(getattr(forward_batch, "extend_num_tokens", 0) or 0), "n_tensors": len(ref)}
                    for k, (gs, _) in _B["gcs"].items():
                        if k in _B["runners"]:
                            _, o2 = run(_B["runners"][k], gs)
                            row[k + "_equal"] = same(ref, o2)
                    row["base_output_overwritten"] = not same(ref, [t.clone() for t in live0])
                    ob, o3 = run(self, None)
                    row["base_repeat_equal"] = same(ref, o3)
                    _log("SELFTEST outputs: " + json.dumps(row))
                    if _B["st_n"] >= NST:
                        _selftest_smid()
                except Exception as e:
                    import traceback
                    _log(f"SELFTEST FAILED {e!r}: " + traceback.format_exc().replace(chr(10), " | ")[-2500:])
                    _B["st_n"] = NST
                    raise
                return ob
            mod.PrefillCudaGraphRunner.execute = execute
            _log(f"VP_BWA_SELFTEST: first {NST} prefills replayed on all SM-rung graphs and compared (validation only)")

    # ---- 1. pacing hooks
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
        # progress of the prefill at layer granularity: an event at each attention break; the work before it (previous graph
        # piece) is q.shape[0] tokens x 1/NLAYERS of a prefill pass. The same events bound the host lead (M7): before this
        # layer is launched at most LEAD_K - 1 launched layers may be unfinished.
        import torch
        if torch.cuda.is_current_stream_capturing():   # 971953: events from graph capture / warm-up flooded q_lay (r_pre ~ 5e7 tok/s)
            return
        ld = _B["lead"]
        if LEAD_K > 0 and len(ld) >= LEAD_K:
            ld[-LEAD_K].synchronize()
            while len(ld) > LEAD_K:
                ld.popleft()
        ev = torch.cuda.Event(enable_timing=True); ev.record(); ld.append(ev)
        # 12-05 busy-time T: the interval from the previous attention break of the SAME prefill call is one full layer of GPU time
        prev = _B.get("lay_prev"); _B["lay_prev"] = ev
        _B["q_lay"].append((ev, (int(q.shape[0]) if q is not None else 0) / NLAYERS, time.perf_counter(), prev, _B.get("cur_ntok", 0)))

    def _layer_wrap(fn):
        def w(*a, **k):
            if not _is_prefill_stream():
                return fn(*a, **k)
            _layer_ev(a[1] if len(a) > 1 else k.get("q"))
            P = _pacer()
            if P.get(0) == 0:
                return fn(*a, **k)
            import torch
            s = torch.cuda.current_stream()
            if CALIB:
                if _B.get("marked"):
                    P.pace_rel2(s, 0)
                P.mark2(s, 0, acc_on=bool(_B.get("marked")))
            else:
                if _B.get("marked"):
                    P.pace_rel(s, 0)
                P.mark(s, 0)
            _B["marked"] = True   # rung switched on mid-call: mark only, never pace against a stale mark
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
        _log("DecodeCudaGraphRunner.execute: completions timed")

    # ---- 2. + 3. prefill call: stream of the rung, completion timing
    def _p_tp(mod):
        o = mod.TpModelWorker.forward_batch_split_prefill   # pyhook41 (VP_PDMUX_PGRAPH) has already replaced it

        def fbsp(self, batch):
            import torch
            if _B["ctrl"] is None:
                _start()
            cur = torch.cuda.current_stream(); gc = RUNG[LADDER[_B["rung"]]][0]
            gs = _B["gcs"].get(gc, (None, 0))[0] if (gc and SMAXIS and gc in _B["runners"]) else None
            ntok = int(getattr(batch, "extend_num_tokens", 0) or sum(getattr(batch, "extend_lens", None) or [0]))
            if ntok == 0 and "ntok" not in _B["warned"]:
                _B["warned"].add("ntok"); _log("WARNING: prefill extend_num_tokens / extend_lens is 0/missing")
            t0 = time.perf_counter(); _B["inflight_pre"] += 1
            _B["marked"] = False; _B["lead"].clear(); _B["lay_prev"] = None; _B["cur_ntok"] = ntok
            if PACE_AT == "layer" and _pacer().get(0) != 0:
                (_pacer().mark2 if CALIB else _pacer().mark)(gs if gs is not None else cur, 0); _B["marked"] = True
            if gs is None:
                out = o(self, batch)
            else:
                mr = self.model_runner; base = mr.prefill_cuda_graph_runner
                mr.prefill_cuda_graph_runner = _B["runners"][gc]
                gs.wait_stream(cur)
                try:
                    with torch.cuda.stream(gs):
                        out = o(self, batch)
                finally:
                    mr.prefill_cuda_graph_runner = base
                cur.wait_stream(gs)
            ev = torch.cuda.Event(); ev.record(cur)
            _B["q_pre"].append((ev, ntok, t0))
            return out
        mod.TpModelWorker.forward_batch_split_prefill = fbsp
        _log("forward_batch_split_prefill: rung stream + completion timing")

    _TG = {"sglang.srt.layers.attention.flashattention_backend": _p_fa3,
           "sglang.srt.model_executor.runner.decode_cuda_graph_runner": _p_dec,
           "sglang.srt.managers.tp_worker": _p_tp,
           "sglang.srt.model_executor.model_runner": _p_mr,
           "sglang.srt.model_executor.runner.prefill_cuda_graph_runner": _p_pcr}

    class _Ld(importlib.abc.Loader):
        def __init__(self, inner, fn):
            self.inner, self.fn = inner, fn

        def create_module(self, spec):
            return self.inner.create_module(spec)

        def exec_module(self, module):
            self.inner.exec_module(module)   # runs pyhook41's wrapped loader first when it patches the same module
            self.fn(module)

    class _Fd(importlib.abc.MetaPathFinder):
        # chains: asks the finders after itself (pyhook41's included), then wraps whatever loader they return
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

    def _p_smid(mod):
        # 971981: a probe on TritonRunnerCore.run recorded nothing (the FP8 MoE path does not go through it); the decoder layer's
        # forward is always entered inside a captured graph segment, so the probe goes there.
        o = mod.Qwen3MoeDecoderLayer.forward

        def forward(*a, **k):
            import torch
            buf = (_B.get("smbuf") or {}).get(_B.get("capkey") or "")
            if buf is not None and torch.cuda.is_current_stream_capturing():
                _pacer().smids(torch.cuda.current_stream(), buf.numel(), buf.data_ptr())   # probe node inside the graph segment
                _B["smid_nodes"] = _B.get("smid_nodes", 0) + 1
            return o(*a, **k)
        mod.Qwen3MoeDecoderLayer.forward = forward
        _log("VP_BWA_SMIDCHK: SM-id probe at each captured decoder layer (validation only)")

    if PACE_AT == "moe":
        _TG["sglang.srt.layers.moe.moe_runner.triton"] = _p_triton
    if os.environ.get("VP_BWA_SMIDCHK") == "1":
        _TG["sglang.srt.models.qwen3_moe"] = _p_smid
    sys.meta_path.insert(0, _Fd())

    # ---- controller
    def _start():
        with _B["lock"]:
            if _B["ctrl"] is not None:
                return
            pd = os.environ.get("VP_BWA_CTRL_DIR")
            if pd:
                sys.path.insert(0, pd)
            from bwa_ctrl import VERSIONS
            from bwa_ctrl5 import ES8

            class ES8n(ES8):
                def _changed(self, w): return self.lastw is None
            vfin = dict(VERSIONS.get("v5.1", VERSIONS["v5+lag"])); vfin.update(jump=1.2, seq=True, hk=6.0)
            ctrl = ES8n(len(LADDER), origin=ORIGIN, sig=float(os.environ.get("VP_BWA_SIG", "0.02")), eps=0.0005, wtol=0.0,
                        jlow=True, abort=os.environ.get("VP_BWA_ABORT", "B0"), **vfin)
            _B["ctrl"] = ctrl
            for q in ("q_lay", "q_pre", "q_dec"):   # drop anything recorded before serving started
                _B[q].clear()
            _B["inflight_pre"] = 0; _B["inflight_dec"] = 0
            fx = os.environ.get("VP_BWA_FIXED")
            _apply(LADDER.index(fx) if fx else ctrl.setting((1.0, 1.0)))
            threading.Thread(target=_loop, name="vp_bwa", daemon=True).start()
            _log(f"pacing at {PACE_AT}, lead k {LEAD_K}, calib {CALIB}, SM axis {'on, runners ' + str([k for k in _B['runners'] if k]) if SMAXIS else 'off'}; controller ES8 (C2, abort {os.environ.get('VP_BWA_ABORT', 'B0')}), ladder {LADDER} origin {ORIGIN}, fixed {fx}")

    def _drain(q, t1, key=None, items=None, kind=None):
        """pops completed entries; items gets (size, gpu_ms) per entry: decode (bs, step start..end), layer (call ntok,
        previous break..this break of the same call; first break of a call has no interval)."""
        n = 0; lat = []
        while q and q[0][0].query():
            e = q.popleft(); ev, k, t0 = e[0], e[1], e[2]; n += k; lat.append(t1 - t0)
            if key:
                _B[key] -= 1
            if items is not None:
                if kind == "dec" and len(e) > 3:
                    items.append((k, e[3].elapsed_time(ev)))
                elif kind == "lay" and len(e) > 4 and e[3] is not None:
                    items.append((e[4], e[3].elapsed_time(ev)))
        return n, lat

    def _loop():
        WIN = float(os.environ.get("VP_BWA_WIN_MS", "50")) / 1e3   # spans several decode steps (~16 ms each); sig must be re-measured
        wmode = os.environ.get("VP_BWA_W", "eq"); fixed = bool(os.environ.get("VP_BWA_FIXED"))
        s_tpot = float(os.environ.get("VP_BWA_SLO_TPOT_MS", "50")) / 1e3; s_ttft = float(os.environ.get("VP_BWA_SLO_TTFT_MS", "1000")) / 1e3
        lf = open(os.environ["VP_BWA_LOG"], "a") if os.environ.get("VP_BWA_LOG") else None
        import statistics
        from bwa_tref import FillTable, RefTable, window_T
        ref = None
        FILL = os.environ.get("VP_BWA_TREF_MODE", "static") == "fill"   # 12-05 "缺的就補": interpolate / extrapolate + solo-window EMA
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
        r_dec = r_pre = None; w = (1.0, 1.0); prev_cont = False; tl_ = time.perf_counter(); nwin = 0; nobs = 0
        while True:
            time.sleep(max(0.0, tl_ + WIN - time.perf_counter()))
            t1 = time.perf_counter(); dt = t1 - tl_; tl_ = t1
            # a side is busy in the window if it had work in flight at the start or at the end, or completed some in it
            had_dec = _B["inflight_dec"] > 0; had_pre = _B["inflight_pre"] > 0
            di, li = [], []
            nd, ld = _drain(_B["q_dec"], t1, "inflight_dec", di, "dec"); _, lp = _drain(_B["q_pre"], t1, "inflight_pre")
            npf, _ = _drain(_B["q_lay"], t1, None, li, "lay")
            busy_dec = had_dec or nd > 0 or _B["inflight_dec"] > 0; busy_pre = had_pre or npf > 0 or _B["inflight_pre"] > 0
            cont = busy_dec and busy_pre
            # 12-05: T = sum(solo reference ms) / sum(GPU busy ms) per side (bwa_tref); idle side -> no T; observe needs both
            wt = window_T(di, li, ref, MINB) if ref is not None else dict(tv=None, tl=None, bd=0.0, bp=0.0, miss_d=0, miss_p=0)
            tv = wt["tv"] if cont else None
            tl = wt["tl"] if cont else None
            if FILL and ref is not None and not cont:   # only windows where the OTHER side is idle update the table
                if di and not busy_pre:
                    ref.update("dec", di)
                elif li and not busy_dec:
                    ref.update("pre", li)
                if tfl and nwin % 1200 == 0:
                    tfl.write(json.dumps(dict(t=t1, nwin=nwin, n_est=ref.n_est, n_upd=ref.n_upd, n_new=ref.n_new, **ref.snapshot())) + "\n")
            if sl and (di or li):
                sl.write(json.dumps(dict(t=t1, dt=dt, cont=cont, rung=LADDER[_B["rung"]], d=[(b, round(x, 4)) for b, x in di],
                                         l=[(n_, round(x, 4)) for n_, x in li])) + "\n")
            if wmode == "A" and cont and prev_cont and ld:
                w = (dt / max(1, len(ld)) / s_tpot, (sum(lp) / len(lp) / s_ttft) if lp else w[1])
            if CALIB and _B["calib"] is not None:
                _B["calib"].update()
            rung = _B["rung"]
            if not fixed and tv is not None and tl is not None:
                ctrl = _B["ctrl"]; ctrl.observe(w, tv, tl); nobs += 1
                nxt = ctrl.setting(w)
                if nxt != rung:
                    _apply(nxt)
            prev_cont = cont; nwin += 1
            if lf:
                lf.write(json.dumps(dict(t=t1, dt=dt, rung=LADDER[rung], nd=nd, np=npf, cont=cont, tv=tv, tl=tl, w=w,
                                         bd=round(wt["bd"], 3), bp=round(wt["bp"], 3), Tv1=wt["tv"], Tl1=wt["tl"],
                                         miss=(wt["miss_d"], wt["miss_p"]))) + "\n")
                if nwin % 100 == 0:
                    lf.flush()
                    if sl:
                        sl.flush()
            if nwin % 6000 == 0:
                _log(f"windows {nwin}, observed {nobs}, rung {LADDER[_B['rung']]}")

    _log("installed (pyhook41 loaded from " + _PH41 + ")")
