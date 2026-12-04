"""pyhook43 -- G3: the BWA controller in SGLang serving (pd/BWA_PLAN.md 7a; 2026-12-05). NOT yet run in serving.

Loads src/pyhook41/sitecustomize.py unchanged (exec of its source; pyhook41 is not modified), then, with VP_BWA=1 (requires
VP_PDMUX_PRIO + VP_PDMUX_ASYNC + VP_PDMUX_PGRAPH, i.e. the pdpriogo arm), adds:

 1. Pacing (bandwidth axis = the pm85 / pm70 / pm55 / pm40 rungs of the microbench pmoe ladder, which are duty cycles):
    * TritonRunnerCore.run (the whole fused-MoE block: w13, act, w2, sum) on a prefill stream -> k_mark before, k_pace_rel after,
      slot 0. Inside the breakable prefill graph these are two extra graph nodes; the duty is read at run time from host-mapped
      memory (src/pyhook43/vp_pace.cu), so a rung change needs no re-capture.
    * FlashAttentionBackend.forward_extend on a prefill stream (eager, between graph pieces) -> same, slot 1.
    Decode calls (any other stream) are never paced.
 2. SM axis (pm@92 / pm@64s / pm@40): the whole prefill call (graph pieces + eager attention) runs on a green-context stream
    (vp_gc.so), ordered with events against the pdmux prefill stream. Placement groups: VP_BWA_P64S (default the table / measured
    hgpn020-012 value 0..7). The per-node side check (yld_place) is NOT wired yet: the log says "side not verified".
 3. Controller (thread, 10 ms windows): completions are timed with CUDA events (decode: DecodeCudaGraphRunner.execute, bs tokens;
    prefill: the split-prefill call, extend tokens). T_v / T_l = window token rate / single-side rate; single-side rates are EMAs over
    windows where only that side had work. Only windows where both sides had work are contention windows (observe()); weights:
    VP_BWA_W=eq -> (1, 1); VP_BWA_W=A -> (TPOT / VP_BWA_SLO_TPOT_MS, prefill latency / VP_BWA_SLO_TTFT_MS), updated only on clean
    contention windows (this and the previous window contended). Controller = bwa_ctrl5.ES8 with NoReset, jlow=True (C2),
    abort=VP_BWA_ABORT (default B0), eps 0.0005, VFIN (V51 + jump 1.2, seq, hk 6). Ladder (end, without "part", which would need
    the decode graphs on a partition): [pm@64s, pm@92, pmoe, pm85, pm70, pm55, pm40, pm@40], origin 2 (= pmoe, the unthrottled
    baseline). VP_BWA_FIXED=<rung> pins a rung (fixed arms / calibration).
 4. Log: VP_BWA_LOG (jsonl, one line per window) and stderr summaries.
Known gaps (to settle in the smoke): the rung's stream applies from the next prefill call (pacing applies at once); allocator
reuse across the green-context stream (outputs are used on the pdmux stream after an event wait); green-context streams have the
default (lowest) priority, the same as the pdmux prefill stream.
"""
import os
import sys

_PH41 = os.environ.get("VP_PH41_SITE") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pyhook41", "sitecustomize.py")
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

    _B = {"pacer": None, "pre_ptrs": set(), "gcs": {}, "rung": None, "ctrl": None, "lock": threading.Lock(),
          "q_dec": collections.deque(), "q_pre": collections.deque(), "busy_pre": 0, "busy_dec": 0}
    LADDER = ["pm@64s", "pm@92", "pmoe", "pm85", "pm70", "pm55", "pm40", "pm@40"]
    ORIGIN = 2
    RUNG = {"pm@64s": ("P64s", 1.0), "pm@92": ("P92", 1.0), "pmoe": (None, 1.0), "pm85": (None, 0.85), "pm70": (None, 0.70),
            "pm55": (None, 0.55), "pm40": (None, 0.40), "pm@40": ("P40", 1.0)}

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
        P.set_rel(0, duty); P.set_rel(1, duty); _B["rung"] = idx

    def _gc_streams():
        if _B["gcs"] or not os.environ.get("VP_GC_LIB"):
            return _B["gcs"]
        import ctypes
        import torch
        lib = ctypes.CDLL(os.environ["VP_GC_LIB"])
        p64s = [int(x) for x in os.environ.get("VP_BWA_P64S", "0,1,2,3,4,5,6,7").split(",")]
        for a_nm, ga, b_nm, gb in (("P92", list(range(5, 16)), "P40", list(range(5))), ("P64s", p64s, None, [15])):
            A_ = (ctypes.c_int * len(ga))(*ga); B_ = (ctypes.c_int * len(gb))(*gb)
            o = (ctypes.c_ulonglong * 2)(); nn = (ctypes.c_int * 2)()
            rc = lib.vp_gc_streams(A_, len(ga), B_, len(gb), o, nn)
            if rc != 0:
                _log(f"vp_gc_streams rc {rc} for {a_nm}: SM-axis rungs disabled"); return _B["gcs"]
            _B["gcs"][a_nm] = (torch.cuda.ExternalStream(stream_ptr=o[0]), int(nn[0]))
            if b_nm:
                _B["gcs"][b_nm] = (torch.cuda.ExternalStream(stream_ptr=o[1]), int(nn[1]))
        _B["pre_ptrs"] = set()
        _log("green contexts " + ", ".join(f"{k} {v[1]} SM" for k, v in _B["gcs"].items()) + f" (P64s groups {p64s}; side not verified)")
        return _B["gcs"]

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

    def _p_triton(mod):
        mod.TritonRunnerCore.run = _pace_wrap(mod.TritonRunnerCore.run, 0)
        _log("TritonRunnerCore.run: prefill-stream calls paced (slot 0)")

    def _p_fa3(mod):
        mod.FlashAttentionBackend.forward_extend = _pace_wrap(mod.FlashAttentionBackend.forward_extend, 1)
        _log("FlashAttentionBackend.forward_extend: prefill-stream calls paced (slot 1)")

    # ---- 3. completion timing
    def _p_dec(mod):
        o = mod.DecodeCudaGraphRunner.execute

        def execute(self, forward_batch, *a, **k):
            import torch
            _B["busy_dec"] += 1
            out = o(self, forward_batch, *a, **k)
            ev = torch.cuda.Event(); ev.record()
            _B["q_dec"].append((ev, int(getattr(forward_batch, "batch_size", 0) or 0), time.perf_counter()))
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
            gs = _gc_streams().get(gc, (None, 0))[0] if gc else None
            ntok = int(sum(getattr(batch, "extend_lens", []) or [0]))
            t0 = time.perf_counter(); _B["busy_pre"] += 1
            if gs is None:
                out = o(self, batch)
            else:
                gs.wait_stream(cur)
                with torch.cuda.stream(gs):
                    out = o(self, batch)
                cur.wait_stream(gs)
            ev = torch.cuda.Event(); ev.record(cur)
            _B["q_pre"].append((ev, ntok, t0))
            return out
        mod.TpModelWorker.forward_batch_split_prefill = fbsp
        _log("forward_batch_split_prefill: rung stream + completion timing")

    _TG = {"sglang.srt.layers.moe.moe_runner.triton": _p_triton,
           "sglang.srt.layers.attention.flashattention_backend": _p_fa3,
           "sglang.srt.model_executor.runner.decode_cuda_graph_runner": _p_dec,
           "sglang.srt.managers.tp_worker": _p_tp}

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
            fx = os.environ.get("VP_BWA_FIXED")
            _apply(LADDER.index(fx) if fx else ctrl.setting((1.0, 1.0)))
            _gc_streams()
            threading.Thread(target=_loop, name="vp_bwa", daemon=True).start()
            _log(f"controller ES8 (C2, abort {os.environ.get('VP_BWA_ABORT', 'B0')}), ladder {LADDER} origin {ORIGIN}, fixed {fx}")

    def _drain(q, t1):
        n = 0; lat = []
        while q and q[0][0].query():
            ev, k, t0 = q.popleft(); n += k; lat.append(t1 - t0)
        return n, lat

    def _loop():
        WIN = float(os.environ.get("VP_BWA_WIN_MS", "10")) / 1e3
        wmode = os.environ.get("VP_BWA_W", "eq"); fixed = bool(os.environ.get("VP_BWA_FIXED"))
        s_tpot = float(os.environ.get("VP_BWA_SLO_TPOT_MS", "50")) / 1e3; s_ttft = float(os.environ.get("VP_BWA_SLO_TTFT_MS", "1000")) / 1e3
        lf = open(os.environ["VP_BWA_LOG"], "a") if os.environ.get("VP_BWA_LOG") else None
        r_dec = r_pre = None; w = (1.0, 1.0); prev_cont = False; tl_ = time.perf_counter(); nwin = 0; nobs = 0
        while True:
            time.sleep(max(0.0, tl_ + WIN - time.perf_counter()))
            t1 = time.perf_counter(); dt = t1 - tl_; tl_ = t1
            had_dec = _B["busy_dec"] > 0 or bool(_B["q_dec"]); had_pre = bool(_B["q_pre"])
            nd, ld = _drain(_B["q_dec"], t1); npf, lp = _drain(_B["q_pre"], t1)
            _B["busy_dec"] = 0
            busy_dec = nd > 0 or bool(_B["q_dec"]); busy_pre = npf > 0 or had_pre or bool(_B["q_pre"])
            cont = busy_dec and busy_pre
            if busy_dec and not busy_pre and nd:
                r_dec = nd / dt if r_dec is None else 0.9 * r_dec + 0.1 * nd / dt
            if busy_pre and not busy_dec and npf:
                r_pre = npf / dt if r_pre is None else 0.9 * r_pre + 0.1 * npf / dt
            tv = (nd / dt) / r_dec if (cont and r_dec) else None
            tl = (npf / dt) / r_pre if (cont and r_pre) else None
            if wmode == "A" and cont and prev_cont and ld:
                w = (dt / max(1, len(ld)) / s_tpot, (sum(lp) / len(lp) / s_ttft) if lp else w[1])
            rung = _B["rung"]
            if not fixed and tv is not None and tl is not None:
                ctrl = _B["ctrl"]; ctrl.observe(w, tv, tl); nobs += 1
                nxt = ctrl.setting(w)
                if nxt != rung:
                    _apply(nxt)
            prev_cont = cont; nwin += 1
            if lf:
                lf.write(json.dumps(dict(t=t1, dt=dt, rung=LADDER[rung], nd=nd, np=npf, cont=cont, tv=tv, tl=tl, w=w,
                                         r_dec=r_dec, r_pre=r_pre)) + "\n")
                if nwin % 100 == 0:
                    lf.flush()
            if nwin % 6000 == 0:
                _log(f"windows {nwin}, observed {nobs}, rung {LADDER[_B['rung']]}, r_dec {r_dec}, r_pre {r_pre}")

    _log("installed (pyhook41 loaded from " + _PH41 + ")")
