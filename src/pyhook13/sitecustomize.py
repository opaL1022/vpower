# vPower: GPC-aware layouts for SGLang PD-multiplexing (pdmux).
# When VP_PDMUX_LAYOUT is set, sgl_kernel.spatial.create_greenctx_stream_by_value(prefill_sm, decode_sm) is replaced:
# the two green-context streams are built from explicit 8-SM groups (vp_gc.so) instead of "first N SMs / the rest".
#   VP_PDMUX_LAYOUT=spread : decode = half of every GPC (groups 0..7), prefill = the other halves + remainder
#   VP_PDMUX_LAYOUT=conc   : decode = 4 whole GPCs (1,8,2,9,3,10,4,11), prefill = the rest
# Group g<8 = GPC g TPC0-3, 7+g = GPC g TPC4-7, 15 = remainder (from the per-SM clock map on H200).
# VP_PDMUX_SMIDS=1 prints the SM ids each created stream actually runs on (also for the unpatched default).
import os
import sys
import time

_layout = os.environ.get("VP_PDMUX_LAYOUT", "")
_probe = os.environ.get("VP_PDMUX_SMIDS", "")
LAYOUTS = {
    "spread": ([8, 9, 10, 11, 12, 13, 14, 15], [0, 1, 2, 3, 4, 5, 6, 7]),
    "conc": ([0, 15, 5, 12, 6, 13, 7, 14], [1, 8, 2, 9, 3, 10, 4, 11]),
    # pyhook11: decode 40 SM (TPC0-3 of GPC 0-4) | prefill 92 SM (the rest + remainder)
    "spread40": ([5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15], [0, 1, 2, 3, 4]),
}

if _layout or _probe:
    try:
        import ctypes
        import torch
        import sgl_kernel.spatial as _sp
        from torch.cuda.streams import ExternalStream

        _lib = ctypes.CDLL(os.environ.get("VP_GC_LIB", "vp_gc.so"))
        _orig = _sp.create_greenctx_stream_by_value

        def _smids(stream_ptr):
            buf = (ctypes.c_int * 256)()
            n = _lib.vp_gc_smids(ctypes.c_ulonglong(stream_ptr), buf, 256)
            ids = list(buf[: max(0, min(n, 256))])
            return n, ids

        def _patched(SM_a, SM_b, device_id=None):
            if device_id is None:
                device_id = torch.cuda.current_device()
            if _layout in LAYOUTS:
                ga, gb = LAYOUTS[_layout]
                A = (ctypes.c_int * len(ga))(*ga); B = (ctypes.c_int * len(gb))(*gb)
                out = (ctypes.c_ulonglong * 2)(); sms = (ctypes.c_int * 2)()
                rc = _lib.vp_gc_streams(A, len(ga), B, len(gb), out, sms)
                if rc != 0:
                    raise RuntimeError(f"vp_gc_streams failed rc={rc}")
                dev = torch.device(f"cuda:{device_id}")
                sa, sb = ExternalStream(stream_ptr=out[0], device=dev), ExternalStream(stream_ptr=out[1], device=dev)
                print(f"[vp_pdmux] layout={_layout} requested ({SM_a},{SM_b}) -> prefill {sms[0]} SMs groups {ga}, "
                      f"decode {sms[1]} SMs groups {gb}", file=sys.stderr, flush=True)
            else:
                sa, sb = _orig(SM_a, SM_b, device_id)
                print(f"[vp_pdmux] default spatial streams ({SM_a},{SM_b})", file=sys.stderr, flush=True)
            if _probe:
                for nm, s in (("prefill", sa), ("decode", sb)):
                    n, ids = _smids(s.cuda_stream)
                    print(f"[vp_pdmux] {nm} stream runs on {n} SMs: {ids}", file=sys.stderr, flush=True)
            return sa, sb

        _sp.create_greenctx_stream_by_value = _patched
        import sgl_kernel as _sk
        if hasattr(_sk, "create_greenctx_stream_by_value"):
            _sk.create_greenctx_stream_by_value = _patched
    except Exception as e:  # never break the interpreter
        print(f"[vp_pdmux] hook not installed: {e!r}", file=sys.stderr, flush=True)


# SGLang 0.5.19 pdmux bit-rot: the mixin reads self.gpu_id / self.tp_size, which Scheduler moved into self.ps
# (AttributeError for every pdmux run, hook or not). When VP_PDMUX_FIX is set, add a __getattr__ fallback to
# self.ps right after that module is imported -- no eager sglang import.
# vPower prefill admission control for pdmux (VP_PDMUX_CTL=fixed|itl|therm).
# Knob: pdmux's split_forward_token_budget (layers of the split prefill launched per decode iteration =
# budget // prefill tokens). The controller thread (scheduler process only) reads the decode-step interval
# (time between decode batch results) and NVML, and sets the budget:
#   fixed : budget = VP_PDMUX_BUDGET (log only)
#   itl   : AIMD on decode-step p90 vs VP_PDMUX_SLO_MS (halve when over, +VP_PDMUX_STEP when < 0.8*SLO)
#   therm : itl + cut 30% while NVML reports a thermal / power-cap clock event or temp >= VP_PDMUX_TEMP_C
# Every 100 ms a CSV row goes to VP_PDMUX_LOG.
_VP_INFLIGHT = [0]


def _install_ctl(cls):
    import collections
    import threading
    import time

    mode = os.environ.get("VP_PDMUX_CTL", "fixed")
    b0 = int(os.environ.get("VP_PDMUX_BUDGET", "65536"))
    slo = float(os.environ.get("VP_PDMUX_SLO_MS", "15")) / 1000.0
    step = int(os.environ.get("VP_PDMUX_STEP", "2048"))
    bmin, bmax = int(os.environ.get("VP_PDMUX_BMIN", "1024")), int(os.environ.get("VP_PDMUX_BMAX", "65536"))
    tlim = float(os.environ.get("VP_PDMUX_TEMP_C", "59"))
    logp = os.environ.get("VP_PDMUX_LOG", "")
    st = {"budget": b0, "ts": collections.deque(maxlen=4096), "started": False,
          "dec": collections.deque(maxlen=4096), "pf": collections.deque(maxlen=4096), "pend": None}

    class _Cfg:
        def __init__(self, inner):
            object.__setattr__(self, "_inner", inner)

        def __getattr__(self, name):
            if name == "split_forward_token_budget":
                return st["budget"]
            return getattr(object.__getattribute__(self, "_inner"), name)

    def _loop():
        try:
            import pynvml
            pynvml.nvmlInit()
            h = pynvml.nvmlDeviceGetHandleByIndex(0)  # one GPU per job (cgroup-restricted)
        except Exception as e:
            print(f"[vp_ctl] nvml unavailable: {e!r}", file=sys.stderr, flush=True)
            h = None
        THERM = 0x20 | 0x40 | 0x8  # sw thermal, hw thermal, hw slowdown
        PCAP = 0x4
        f = open(logp, "w", buffering=1) if logp else None
        if f:
            f.write("t,budget,n_steps,step_p50_ms,step_p90_ms,power_w,sm_mhz,temp_c,reasons,dec_gpu_p50_ms,dec_cpu_p50_ms,pf_cpu_ms_per_s,n_pf\n")
        t0 = time.perf_counter()
        last_adj = 0.0
        while True:
            time.sleep(0.1)
            now = time.perf_counter()
            ts = [t for t in list(st["ts"]) if now - t < 0.5]
            iv = sorted(b - a for a, b in zip(ts, ts[1:]) if b - a < 0.2)
            p50 = iv[len(iv) // 2] if iv else 0.0
            p90 = iv[int(len(iv) * 0.9)] if iv else 0.0
            pw = mhz = tc = 0
            rs = 0
            if h is not None:
                try:
                    pw = pynvml.nvmlDeviceGetPowerUsage(h) / 1000.0
                    mhz = pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_SM)
                    tc = pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU)
                    rs = pynvml.nvmlDeviceGetCurrentClocksEventReasons(h)
                except Exception:
                    pass
            st["mhz"] = mhz
            b = st["budget"]
            if mode in ("itl", "therm") and len(iv) >= 5 and now - last_adj >= 0.2:
                if p90 > slo:
                    b = max(bmin, b // 2); last_adj = now
                elif p90 < 0.8 * slo:
                    b = min(bmax, b + step)
                if mode == "therm" and ((rs & (THERM | PCAP)) or tc >= tlim):
                    b = max(bmin, int(b * 0.7)); last_adj = now
                st["budget"] = b
            if f:
                dk = [d for d in list(st["dec"]) if now - d[0] < 0.5]
                pk = [d for d in list(st["pf"]) if now - d[0] < 0.5]
                g50 = sorted(d[1] for d in dk)[len(dk) // 2] if dk else 0.0
                c50 = sorted(d[2] for d in dk)[len(dk) // 2] if dk else 0.0
                pfs = sum(d[1] for d in pk) / 0.5
                f.write(f"{now - t0:.2f},{b},{len(iv)},{p50 * 1e3:.2f},{p90 * 1e3:.2f},{pw:.0f},{mhz},{tc},{rs},"
                        f"{g50:.2f},{c50:.2f},{pfs:.1f},{len(pk)}\n")

    orig_init = cls.init_pdmux
    _sp = os.environ.get("VP_PDMUX_STEPLOG", "")
    steplog = open(_sp, "w", buffering=1) if _sp else None
    if steplog is not None:
        steplog.write("t,bs,seq_sum,pf_inflight,gpu_ms,cpu_ms,sm_mhz\n")

    def init_pdmux(self):
        orig_init(self)
        self.pdmux_config = _Cfg(self.pdmux_config)
        orig_pbr = self.process_batch_result

        def pbr(batch, result):
            r = orig_pbr(batch, result)
            try:
                if batch.forward_mode.is_decode():
                    st["ts"].append(time.perf_counter())
                    pend = st["pend"]
                    if pend is not None:
                        st["pend"] = None
                        pend[1].synchronize()
                        g = pend[0].elapsed_time(pend[1])
                        st["dec"].append((time.perf_counter(), g, pend[2]))
                        if steplog is not None:
                            steplog.write(f"{time.perf_counter():.4f},{pend[3]},{pend[4]},{pend[5]},{g:.3f},{pend[2]:.3f},{st.get('mhz', 0)}\n")
            except Exception:
                pass
            return r

        self.process_batch_result = pbr
        orig_rb = self.run_batch

        def rb(batch, *a, **k):
            import torch
            try:
                is_dec = batch.forward_mode.is_decode()
            except Exception:
                is_dec = False
            t = time.perf_counter()
            e0 = None
            if is_dec:
                e0 = torch.cuda.Event(enable_timing=True); e0.record()
            r = orig_rb(batch, *a, **k)
            dt = (time.perf_counter() - t) * 1e3
            if is_dec:
                e1 = torch.cuda.Event(enable_timing=True); e1.record()
                try:
                    bs = batch.batch_size(); ss = int(getattr(batch, "seq_lens_sum", 0) or 0)
                except Exception:
                    bs = ss = -1
                st["pend"] = (e0, e1, dt, bs, ss, _VP_INFLIGHT[0])
            else:
                st["pf"].append((time.perf_counter(), dt))
            return r

        self.run_batch = rb
        if not st["started"]:
            st["started"] = True
            threading.Thread(target=_loop, daemon=True).start()
        print(f"[vp_ctl] pdmux admission control mode={mode} budget0={b0} slo={slo * 1e3:.1f}ms", file=sys.stderr, flush=True)

    cls.init_pdmux = init_pdmux


# vPower decoupled pdmux loop (VP_PDMUX_ASYNC=1). SGLang's event_loop_pdmux is one thread in lockstep: every
# iteration launches the decode step, then launches the next layers of the split prefill from Python, then waits
# for decode. A prefill launch holds the scheduler thread for tens of ms (68 ms per call on Qwen3-30B-A3B), so
# decode cannot be launched meanwhile and ~10% of tokens see a 70 ms gap. Here the whole prefill forward is
# launched from a worker thread on the prefill green-context stream; the scheduler thread keeps stepping decode
# and only merges the prefill when its completion event has fired. Stream groups change only when no prefill is
# in flight (on create and on merge), like the original.
def _install_async(cls, mod):
    import threading
    import torch

    get_idx = mod.get_current_stream_idx
    set_status = mod.set_pdmux_status

    # sglang.srt.model_executor.forward_context keeps the active ForwardContext in a module global (its docstring:
    # "If worker threads ever share a process, migrate to contextvars.ContextVar"). With a prefill thread the decode
    # thread's forward would overwrite / reset it mid-prefill. Make it per-thread by swapping the functions' code
    # objects (other modules imported the function objects themselves, so rebinding names would not reach them).
    import sglang.srt.model_executor.forward_context as fc
    fc._vp_tl = threading.local()

    def _set(ctx):
        tl = _vp_tl  # noqa: F821  (resolved in fc's globals)
        prev = getattr(tl, "cur", None)
        tl.cur = ctx
        return prev

    def _has():
        return getattr(_vp_tl, "cur", None) is not None  # noqa: F821

    def _get():
        cur = getattr(_vp_tl, "cur", None)  # noqa: F821
        assert cur is not None, "no forward context active (vp thread-local)"
        return cur

    fc.set_forward_context.__code__ = _set.__code__
    fc.has_forward_context.__code__ = _has.__code__
    fc.get_forward_context.__code__ = _get.__code__
    sys.setswitchinterval(float(os.environ.get("VP_PDMUX_SWITCH_S", "0.0005")))

    @torch.inference_mode()
    def event_loop_pdmux_async(self):
        stream_idx = get_idx()
        prefill_stream, decode_stream = self.stream_groups[stream_idx]
        nl = self.model_config.num_hidden_layers
        job = None
        torch.cuda.empty_cache()
        dev = torch.cuda.current_device()

        def worker(j):
            try:
                torch.cuda.set_device(dev)
                with torch.inference_mode(), torch.cuda.stream(j["stream"]):
                    set_status(True)
                    b = j["batch"]
                    b.split_forward_count = nl - b.split_index
                    j["res"] = self.run_batch(b)
                    b.split_index = nl
                    b.split_prefill_finished = True
                    j["ev"] = j["stream"].record_event()
            except BaseException as e:  # surface in the scheduler thread
                j["err"] = e
            j["done"].set()

        _LL = os.environ.get("VP_LOOPLOG", "")
        _llf = open(_LL, "w", buffering=1) if _LL else None
        if _llf:
            _llf.write("t,bs,inflight,recv_ms,form_ms,urb_ms,launch_ms,wait_ms,pbr_ms,merge_ms,gpu_ms,gap_ms\n")
        _prev_e1 = [None]
        while True:
            _t0 = time.perf_counter()
            with torch.cuda.stream(decode_stream):
                set_status(False)
                self.process_input_requests(self.request_receiver.recv_requests())
                running_batch = self.running_batch
            _t1 = time.perf_counter()

            if job is None:
                with torch.cuda.stream(prefill_stream):
                    set_status(True)
                    created, running_batch = self.update_split_prefill_batch(0, running_batch=running_batch)
                    self.running_batch = running_batch
                if created:
                    decode_stream.synchronize()
                    stream_idx, (prefill_stream, decode_stream) = self.adjust_stream_groups(running_batch=running_batch)
                    job = {"batch": self.split_prefill_batch, "stream": prefill_stream, "done": threading.Event()}
                    _VP_INFLIGHT[0] = 1
                    threading.Thread(target=worker, args=(job,), daemon=True).start()

            _t2 = time.perf_counter()
            with torch.cuda.stream(decode_stream):
                set_status(False)
                running_batch = self.update_running_batch(running_batch)
                self.running_batch = running_batch
                if running_batch and not running_batch.is_empty():
                    _t3 = time.perf_counter()
                    if _llf:
                        _e0 = torch.cuda.Event(enable_timing=True); _e0.record(decode_stream)
                    _inf = 1 if job is not None else 0
                    res = self.run_batch(running_batch)
                    _t4 = time.perf_counter()
                    if _llf:
                        _e1 = torch.cuda.Event(enable_timing=True); _e1.record(decode_stream)
                    decode_stream.synchronize()
                    _t5 = time.perf_counter()
                    self.process_batch_result(running_batch, res)
                    _t6 = time.perf_counter()
                    if _llf:
                        g = _e0.elapsed_time(_e1)
                        gap = _prev_e1[0].elapsed_time(_e0) if _prev_e1[0] is not None else -1
                        _prev_e1[0] = _e1
                        _llf.write(f"{_t6:.4f},{running_batch.batch_size()},{_inf},{(_t1-_t0)*1e3:.3f},{(_t2-_t1)*1e3:.3f},{(_t3-_t2)*1e3:.3f},"
                                   f"{(_t4-_t3)*1e3:.3f},{(_t5-_t4)*1e3:.3f},{(_t6-_t5)*1e3:.3f},0,{g:.3f},{gap:.3f}\n")
                elif job is None:
                    self.on_idle()
                else:
                    job["done"].wait(0.0005)

            if job is not None and job["done"].is_set():
                if "err" in job:
                    raise job["err"]
                if job["ev"].query():
                    with torch.cuda.stream(prefill_stream):
                        set_status(True)
                        b = job["batch"]
                        self.process_batch_result(b, job["res"])
                        running_batch = self.running_batch
                        if running_batch and not running_batch.is_empty():
                            running_batch.merge_batch(b)
                        else:
                            running_batch = b
                        self.running_batch = running_batch
                        self.split_prefill_batch = None
                    job = None
                    _VP_INFLIGHT[0] = 0
                    prefill_stream.synchronize()
                    decode_stream.synchronize()
                    stream_idx, (prefill_stream, decode_stream) = self.adjust_stream_groups(running_batch=running_batch)

    @torch.inference_mode()
    def event_loop_pdmux_async_overlap(self):
        # VP_PDMUX_OVERLAP=1 (requires VP_PDMUX_PRIO, server started WITHOUT --disable-overlap-schedule; the pdmux
        # assertion is bypassed): the decode side runs SGLang's own overlap schedule (same order as
        # Scheduler.event_loop_overlap: launch batch i on forward_stream, then process batch i-1's result, then the
        # delayed sample), so the CPU work of step i+1 is hidden behind GPU step i. forward_stream is the shared
        # high-priority decode stream. The prefill worker thread keeps the non-overlap split-prefill path
        # (thread-local enable_overlap=False) on the low-priority prefill stream; its result gets a copy_done event
        # like overlap results. Finished prefills are merged into the running batch between decode launches.
        import collections
        stream_idx = get_idx()
        prefill_stream, decode_stream = self.stream_groups[stream_idx]
        self.forward_stream = decode_stream
        self.forward_stream_ctx = torch.cuda.stream(decode_stream)
        self.tp_worker.model_runner.forward_stream = decode_stream
        nl = self.model_config.num_hidden_layers
        job = None
        dev = torch.cuda.current_device()
        rq = collections.deque()
        self.result_queue = rq
        last = None
        print("[vp_pdmux] decoupled loop with SGLang overlap schedule on the decode side", file=sys.stderr, flush=True)

        def worker(j):
            try:
                torch.cuda.set_device(dev)
                _VP_TL.no_overlap = True
                with torch.inference_mode(), torch.cuda.stream(j["stream"]):
                    set_status(True)
                    b = j["batch"]
                    b.split_forward_count = nl - b.split_index
                    r = self.run_batch(b)
                    b.split_index = nl
                    b.split_prefill_finished = True
                    r.copy_done = torch.cuda.Event()
                    r.copy_to_cpu(return_logprob=b.return_logprob, return_hidden_states=b.return_hidden_states)
                    r.copy_done.record(j["stream"])
                    j["res"] = r
                    j["ev"] = j["stream"].record_event()
            except BaseException as e:
                j["err"] = e
            j["done"].set()

        def pop_and_process():
            tb, tr = rq.popleft()
            self.process_batch_result(tb, tr)

        while True:
            set_status(False)
            self.process_input_requests(self.request_receiver.recv_requests())
            running_batch = self.running_batch
            if job is None:
                with torch.cuda.stream(prefill_stream):
                    set_status(True)
                    created, running_batch = self.update_split_prefill_batch(0, running_batch=running_batch)
                    self.running_batch = running_batch
                set_status(False)
                if created:
                    stream_idx, (prefill_stream, _ds) = self.adjust_stream_groups(running_batch=running_batch)
                    job = {"batch": self.split_prefill_batch, "stream": prefill_stream, "done": threading.Event()}
                    _VP_INFLIGHT[0] = 1
                    threading.Thread(target=worker, args=(job,), daemon=True).start()
            # merge a finished prefill before forming the next decode batch
            if job is not None and job["done"].is_set():
                if "err" in job:
                    raise job["err"]
                if job["ev"].query():
                    b = job["batch"]
                    self.process_batch_result(b, job["res"])
                    running_batch = self.running_batch
                    if running_batch and not running_batch.is_empty():
                        running_batch.merge_batch(b)
                    else:
                        running_batch = b
                    self.running_batch = running_batch
                    self.split_prefill_batch = None
                    job = None
                    _VP_INFLIGHT[0] = 0
                    stream_idx, (prefill_stream, _ds) = self.adjust_stream_groups(running_batch=running_batch)
            running_batch = self.update_running_batch(self.running_batch)
            self.running_batch = running_batch
            batch = running_batch if (running_batch and not running_batch.is_empty()) else None
            res = None
            if batch is not None:
                res = self.run_batch(batch)
                self._apply_war_barrier()
                rq.append((batch.copy(), res))
            if last is not None and rq and (batch is None or len(rq) > 1):
                pop_and_process()
            elif batch is None and job is None and not rq:
                self.on_idle()
            elif batch is None and job is not None:
                job["done"].wait(0.0005)
            if res is not None:
                self.launch_batch_sample_if_needed(res, batch)
            last = batch
            self.last_batch = batch

    if os.environ.get("VP_PDMUX_OVERLAP") == "1":
        cls.event_loop_pdmux = event_loop_pdmux_async_overlap
        print("[vp_pdmux] event_loop_pdmux replaced by the decoupled loop WITH decode-side overlap", file=sys.stderr, flush=True)
        return
    cls.event_loop_pdmux = event_loop_pdmux_async
    print("[vp_pdmux] event_loop_pdmux replaced by the decoupled (prefill worker thread) loop", file=sys.stderr, flush=True)


if os.environ.get("VP_PDMUX_FIX"):
    import importlib.abc
    import importlib.machinery

    _TARGET = "sglang.srt.multiplex.multiplexing_mixin"

    class _FixLoader(importlib.abc.Loader):
        def __init__(self, inner):
            self.inner = inner

        def create_module(self, spec):
            return self.inner.create_module(spec)

        def exec_module(self, module):
            self.inner.exec_module(module)
            cls = getattr(module, "SchedulerMultiplexMixin", None)
            if cls is not None and "__getattr__" not in cls.__dict__:
                # Scheduler moved gpu_id / tp_size / ... into self.ps (parallel state); pdmux still uses the old
                # names. Fall back to self.ps.<name> only when normal lookup fails.
                def _fallback(self, name):
                    if name == "ps":
                        raise AttributeError(name)
                    try:
                        ps = object.__getattribute__(self, "ps")
                    except AttributeError:
                        raise AttributeError(name)
                    if hasattr(ps, name):
                        return getattr(ps, name)
                    raise AttributeError(name)
                cls.__getattr__ = _fallback
                print("[vp_pdmux] patched SchedulerMultiplexMixin: missing attrs fall back to self.ps", file=sys.stderr, flush=True)
            if cls is not None and os.environ.get("VP_PDMUX_CTL"):
                _install_ctl(cls)
            if cls is not None and os.environ.get("VP_PDMUX_ASYNC"):
                _install_async(cls, module)
            if cls is not None and os.environ.get("VP_PDMUX_PRIO"):
                # No SM partition: every stream group becomes (low-priority prefill stream, high-priority decode
                # stream) on the whole GPU, so the block scheduler serves decode first and prefill fills the rest
                # (work-conserving sharing by priority instead of isolation by partition).
                _orig_isg_p = module.initialize_stream_groups

                def _isg_p(gpu_id, config):
                    _orig_isg_p(gpu_id, config)
                    import torch
                    import sglang.srt.multiplex.pdmux_context as pc
                    lo, hi = torch.cuda.Stream.priority_range()
                    n = len(pc.STREAM_GROUPS)
                    if os.environ.get("VP_PDMUX_OVERLAP") == "1":
                        _ps, _ds = torch.cuda.Stream(gpu_id, priority=lo), torch.cuda.Stream(gpu_id, priority=hi)
                        pc.STREAM_GROUPS[:] = [(_ps, _ds) for _ in range(n)]
                    else:
                        pc.STREAM_GROUPS[:] = [(torch.cuda.Stream(gpu_id, priority=lo), torch.cuda.Stream(gpu_id, priority=hi))
                                               for _ in range(n)]
                    tot = pc.SM_COUNTS[0][0]
                    pc.SM_COUNTS[:] = [(tot, tot)] * n
                    print(f"[vp_pdmux] priority sharing: {n} groups, prefill prio {lo}, decode prio {hi}, no SM partition", file=sys.stderr, flush=True)

                module.initialize_stream_groups = _isg_p
            if cls is not None and os.environ.get("VP_PDMUX_DEC_PIN"):
                # Decode-only stream group reuses the split group's decode green-context stream, so decode always
                # runs on the same SMs whether or not a prefill is in flight (separates "fewer SMs" from interference).
                _orig_isg = module.initialize_stream_groups

                def _isg(gpu_id, config):
                    _orig_isg(gpu_id, config)
                    import sglang.srt.multiplex.pdmux_context as pc
                    pc.STREAM_GROUPS[-1] = (pc.STREAM_GROUPS[-1][0], pc.STREAM_GROUPS[1][1])
                    pc.SM_COUNTS[-1] = (0, pc.SM_COUNTS[1][1])
                    print(f"[vp_pdmux] decode-only group pinned to the split decode stream ({pc.SM_COUNTS[1][1]} SMs)", file=sys.stderr, flush=True)

                module.initialize_stream_groups = _isg

    class _FixFinder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name != _TARGET:
                return None
            spec = importlib.machinery.PathFinder.find_spec(name, path)
            if spec is not None and spec.loader is not None:
                spec.loader = _FixLoader(spec.loader)
            return spec

    sys.meta_path.insert(0, _FixFinder())


# ---- pyhook8: prefill CUDA graph for the decoupled pdmux loop (VP_PDMUX_PGRAPH=1; use with VP_PDMUX_ASYNC=1 and
# --cuda-graph-bs-prefill <sizes>, which pdmux leaves empty so SGLang disables the prefill graph).
# pdmux runs every prefill as SPLIT_PREFILL through tp_worker.forward_batch_split_prefill -> forward_split_prefill
# (eager, layer by layer; ~82 ms of CPU launch per call on Qwen3-30B-A3B). With the async loop the whole prefill is
# one call anyway, so here that call re-labels the ForwardBatch EXTEND and lets model_runner.forward route it to the
# breakable prefill graph (eager fallback if the token count exceeds the largest captured size).
# The isolation verified in pdm.py (MEASURE "不同步並行（續）") is applied as well:
#   * the breakable prefill graph gets a private CUDA-graph memory pool (SGLang shares one pool with the decode graphs)
#   * prefill-runner graph input buffers get their own names (num_token_non_padded is otherwise shared with decode)
#   * the prefill graph is captured on the prefill stream of stream group VP_PGRAPH_GROUP (default 0; use 1 = the
#     (68, 64) split group for a partitioned layout, so the graph honours the prefill partition) (decode graphs are captured on each
#     group's decode stream); under VP_PDMUX_PRIO there is no SM partition, all streams are whole-GPU.
# Decode already uses pdmux's per-group decode attention backends, prefill uses model_runner.attn_backend.
if os.environ.get("VP_PDMUX_PGRAPH"):
    import importlib.abc
    import importlib.machinery

    _PG_OWNER = [None]
    _PG_STATS = {"graph": 0, "eager": 0}

    def _pg_tp(mod):
        cls = mod.TpModelWorker
        from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode

        def forward_batch_split_prefill(self, batch):
            if batch.split_index != 0:
                raise RuntimeError("VP_PDMUX_PGRAPH expects whole-prefill calls (VP_PDMUX_ASYNC=1)")
            fb = ForwardBatch.init_new(batch, self.model_runner, return_hidden_states_before_norm=False)
            fb.forward_mode = ForwardMode.EXTEND
            batch.split_forward_batch = fb
            out = self.model_runner.forward(fb)
            _PG_STATS["graph" if out.can_run_graph else "eager"] += 1
            n = _PG_STATS["graph"] + _PG_STATS["eager"]
            if n in (1, 10, 100) or n % 1000 == 0:
                print(f"[vp_pgraph] prefill calls: graph {_PG_STATS['graph']} eager {_PG_STATS['eager']} "
                      f"(last {fb.extend_num_tokens if hasattr(fb, 'extend_num_tokens') else '?'} tok)", file=sys.stderr, flush=True)
            logits_output = out.logits_output
            next_token_ids = self.model_runner.sample(logits_output, fb) if logits_output else None
            res = mod.GenerationBatchResult(logits_output=logits_output, can_run_cuda_graph=out.can_run_graph,
                                        expert_distribution_metrics=out.expert_distribution_metrics)
            res.next_token_ids = next_token_ids
            return res

        cls.forward_batch_split_prefill = forward_batch_split_prefill
        print("[vp_pgraph] tp_worker.forward_batch_split_prefill -> EXTEND via the prefill graph runner", file=sys.stderr, flush=True)

    def _pg_inbuf(mod):
        orig = mod.share_input_buffer

        def share(name, buf):
            if _PG_OWNER[0] == "prefill":
                name = "vp_prefill:" + name
            return orig(name, buf)
        mod.share_input_buffer = share
        print(f"[vp_pgraph] {mod.__name__}.share_input_buffer: prefill-runner buffers private", file=sys.stderr, flush=True)

    def _pg_reg(mod):
        import sglang.srt.model_executor.input_buffers as ib
        mod.share_input_buffer = ib.share_input_buffer

    def _pg_pool(mod):
        own = {}

        def pool(dm):
            if "p" not in own:
                own["p"] = dm.graph_pool_handle()
                print(f"[vp_pgraph] breakable prefill graph: private graph pool {own['p']}", file=sys.stderr, flush=True)
            return own["p"]
        mod.get_or_create_global_graph_memory_pool = pool

    def _pg_pcr(mod):
        cls = mod.PrefillCudaGraphRunner
        for meth in ("__init__", "capture"):
            o = getattr(cls, meth)

            def w(self, *a, _o=o, **k):
                prev = _PG_OWNER[0]; _PG_OWNER[0] = "prefill"
                try:
                    return _o(self, *a, **k)
                finally:
                    _PG_OWNER[0] = prev
            setattr(cls, meth, w)
        # GraphSharedOutput is one logits buffer shared by every cuda-graph runner: the prefill graph would write its
        # rows into the buffer the concurrently running decode graph samples from. Prefill uses eager logits instead.
        cls._next_token_logits_buffer = lambda self, rows: None
        print("[vp_pgraph] prefill graph: private (eager) logits, not the shared decode logits buffer", file=sys.stderr, flush=True)
        og = mod.get_or_create_global_graph_capture_stream

        def cap_stream():
            try:
                import sglang.srt.multiplex.pdmux_context as pc
                gi = int(os.environ.get("VP_PGRAPH_GROUP", "0"))
                if pc.STREAM_GROUPS:
                    s = pc.STREAM_GROUPS[gi][0]
                    print(f"[vp_pgraph] prefill graph captured on stream-group-{gi} prefill stream {s} "
                          f"(sm_counts {pc.SM_COUNTS[gi] if pc.SM_COUNTS else '?'})", file=sys.stderr, flush=True)
                    return s
            except Exception as e:
                print(f"[vp_pgraph] stream groups unavailable ({e!r})", file=sys.stderr, flush=True)
            print("[vp_pgraph] prefill graph captured on the global capture stream (no pdmux stream groups yet)", file=sys.stderr, flush=True)
            return og()
        mod.get_or_create_global_graph_capture_stream = cap_stream

    _PG_TARGETS = {
        "sglang.srt.managers.tp_worker": _pg_tp,
        "sglang.srt.model_executor.input_buffers": _pg_inbuf,
        "sglang.srt.model_executor.cuda_graph_buffer_registry": _pg_reg,
        "sglang.srt.model_executor.runner_backend.breakable_cuda_graph_backend": _pg_pool,
        "sglang.srt.model_executor.runner.prefill_cuda_graph_runner": _pg_pcr,
    }

    class _PgLoader(importlib.abc.Loader):
        def __init__(self, inner, fn):
            self.inner, self.fn = inner, fn

        def create_module(self, spec):
            return self.inner.create_module(spec)

        def exec_module(self, module):
            self.inner.exec_module(module)
            try:
                self.fn(module)
            except Exception as e:
                print(f"[vp_pgraph] patch of {module.__name__} failed: {e!r}", file=sys.stderr, flush=True)
                raise

    class _PgFinder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            fn = _PG_TARGETS.get(name)
            if fn is None:
                return None
            spec = importlib.machinery.PathFinder.find_spec(name, path)
            if spec is not None and spec.loader is not None:
                spec.loader = _PgLoader(spec.loader, fn)
            return spec

    sys.meta_path.insert(0, _PgFinder())


# ------------------------------------------------------------------------------------------------------------------
# pyhook10 addition: VP_DEC_ATTN=v3 replaces the FA3 call of FlashAttentionBackend.forward_decode (pure DECODE batches
# only; extend / prefill / mixed-chunk batches go through forward_extend and are untouched) with vp_dec_attn.decode
# (MEASURE.md X3 cont. 4, Triton v3). Falls back to FA3 for anything the kernel does not cover (page size not a
# multiple of VP_DEC_ATTN_BN, non-bf16 KV, sinks / descale / softcap / sliding window / cascade / q_len > 1).
# VP_DEC_ATTN_LOG=1 prints the first fallback reasons and periodic call counts.
if os.environ.get("VP_DEC_ATTN", "") == "v3":
    import importlib.abc
    import importlib.machinery
    import threading

    _da_state = threading.local()
    _da_count = {"v3": 0, "fa3": 0}
    _da_reasons = {}
    _da_log = os.environ.get("VP_DEC_ATTN_LOG", "") == "1"
    # small decode batches stay on FA3 (v3 has no split-KV: bs=1 gives only kv_heads CTAs; MEASURE X3 cont. 5)
    _da_min_bs = int(os.environ.get("VP_DEC_ATTN_MIN_BS", "32"))

    def _da_patch(mod):
        import vp_dec_attn as _vda
        orig_fa = mod.flash_attn_with_kvcache
        cls = mod.FlashAttentionBackend
        orig_dec = cls.forward_decode

        def fa_dispatch(*args, **kw):
            if getattr(_da_state, "on", False) and not args:
                reason = None
                if kw.get("max_seqlen_q", 1) != 1: reason = "q_len"
                elif kw.get("return_softmax_lse", False): reason = "lse"
                elif tuple(kw.get("window_size", (-1, -1))) != (-1, -1): reason = "window"
                elif kw.get("softcap", 0.0) not in (0, 0.0, None): reason = "softcap"
                elif kw.get("ver", 3) != 3: reason = "ver"
                elif any(kw.get(x) is not None for x in ("sinks", "k_descale", "v_descale", "q_descale", "score_mod", "qv", "k", "v")): reason = "extra"
                elif not kw.get("causal", True): reason = "noncausal"
                elif kw["q"].shape[0] < _da_min_bs: reason = f"bs<{_da_min_bs}"
                else:
                    reason = _vda.supported(kw["q"], kw["k_cache"], kw["v_cache"], kw.get("page_table"), kw.get("cache_seqlens"))
                if reason is None:
                    _da_count["v3"] += 1
                    if _da_log and _da_count["v3"] in (1, 1000, 100000):
                        print(f"[vp_dec_attn] v3 calls {_da_count['v3']} fa3 fallbacks {_da_count['fa3']}", file=sys.stderr, flush=True)
                    return _vda.decode(kw["q"], kw["k_cache"], kw["v_cache"], kw["page_table"], kw["cache_seqlens"],
                                       kw["softmax_scale"], out=kw.get("out"))
                _da_count["fa3"] += 1
                if _da_log and _da_reasons.get(reason, 0) < 3:
                    _da_reasons[reason] = _da_reasons.get(reason, 0) + 1
                    print(f"[vp_dec_attn] fallback to FA3: {reason}", file=sys.stderr, flush=True)
            return orig_fa(*args, **kw)

        def forward_decode(self, *a, **k):
            prev = getattr(_da_state, "on", False)
            _da_state.on = True
            try:
                return orig_dec(self, *a, **k)
            finally:
                _da_state.on = prev

        mod.flash_attn_with_kvcache = fa_dispatch
        cls.forward_decode = forward_decode
        print(f"[vp_dec_attn] installed (BLOCK_N {_vda.BLOCK_N}, warps {_vda.NUM_WARPS}, stages {_vda.NUM_STAGES}, min bs {_da_min_bs})", file=sys.stderr, flush=True)

    class _DaLoader(importlib.abc.Loader):
        def __init__(self, inner):
            self.inner = inner

        def create_module(self, spec):
            return self.inner.create_module(spec)

        def exec_module(self, module):
            self.inner.exec_module(module)
            _da_patch(module)

    class _DaFinder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name != "sglang.srt.layers.attention.flashattention_backend":
                return None
            spec = importlib.machinery.PathFinder.find_spec(name, path)
            if spec is not None and spec.loader is not None:
                spec.loader = _DaLoader(spec.loader)
            return spec

    sys.meta_path.insert(0, _DaFinder())


# ---- pyhook12: VP_FWDLOG=<path> -- CUDA events around every ModelRunner.forward (on the current stream); a thread
# writes start/end (ms from a base event), stream, forward mode and batch size, so the GPU idle time between two
# consecutive forwards on the same stream can be computed for any scheduler (overlap or not).
if os.environ.get("VP_FWDLOG"):
    import importlib.abc, importlib.machinery, threading as _th, collections as _co

    def _fw_patch(mod):
        import torch
        cls = mod.ModelRunner
        orig = cls.forward
        st = {"base": None, "q": _co.deque(), "f": open(os.environ["VP_FWDLOG"], "w", buffering=1)}
        st["f"].write("start_ms,end_ms,stream,mode,bs\n")

        def forward(self, forward_batch, *a, **k):
            if st["base"] is None:
                st["base"] = torch.cuda.Event(enable_timing=True); st["base"].record()
            s = torch.cuda.current_stream()
            e0 = torch.cuda.Event(enable_timing=True); e0.record(s)
            out = orig(self, forward_batch, *a, **k)
            e1 = torch.cuda.Event(enable_timing=True); e1.record(s)
            try:
                mode = forward_batch.forward_mode.name; bs = forward_batch.batch_size
            except Exception:
                mode, bs = "?", -1
            st["q"].append((e0, e1, s.cuda_stream, mode, bs))
            return out

        def drain():
            while True:
                time.sleep(0.5)
                while st["q"] and st["q"][0][1].query():
                    e0, e1, sid, mode, bs = st["q"].popleft()
                    try:
                        st["f"].write(f"{st['base'].elapsed_time(e0):.3f},{st['base'].elapsed_time(e1):.3f},{sid},{mode},{bs}\n")
                    except Exception:
                        pass

        cls.forward = forward
        _th.Thread(target=drain, daemon=True).start()
        print("[vp_fwdlog] ModelRunner.forward events on", file=sys.stderr, flush=True)

    class _FwLoader(importlib.abc.Loader):
        def __init__(self, inner): self.inner = inner
        def create_module(self, spec): return self.inner.create_module(spec)
        def exec_module(self, module):
            self.inner.exec_module(module); _fw_patch(module)

    class _FwFinder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name != "sglang.srt.model_executor.model_runner":
                return None
            spec = importlib.machinery.PathFinder.find_spec(name, path)
            if spec is not None and spec.loader is not None:
                spec.loader = _FwLoader(spec.loader)
            return spec

    sys.meta_path.insert(0, _FwFinder())


# ---- pyhook13: VP_PDMUX_OVERLAP=1 support
import threading as _vp_threading
_VP_TL = _vp_threading.local()
if os.environ.get("VP_PDMUX_OVERLAP") == "1":
    import importlib.abc as _ia, importlib.machinery as _im

    def _ov_sched(mod):
        cls = mod.Scheduler

        def _get(self):
            if getattr(_VP_TL, "no_overlap", False):
                return False
            return self.__dict__.get("_vp_eo", False)

        def _set(self, v):
            self.__dict__["_vp_eo"] = v
        cls.enable_overlap = property(_get, _set)
        print("[vp_pdmux] Scheduler.enable_overlap is thread-aware (prefill worker threads see False)", file=sys.stderr, flush=True)

    def _ov_valid(mod):
        # server_args is read-only once resolved, so rebuild check_server_args from its source without the one
        # pdmux-vs-overlap assertion (everything else unchanged)
        import inspect, textwrap, re
        src = textwrap.dedent(inspect.getsource(mod.check_server_args))
        pat = re.compile(r"\n(\s*)assert \(\n\s*cfg\.disable_overlap_schedule\n\s*\), \"PD-Multiplexing is not compatible with overlap schedule\.\"")
        src2, n = pat.subn("\n\\1pass  # vp: pdmux+overlap assertion removed", src)
        if n != 1:
            print(f"[vp_pdmux] could not remove the pdmux overlap assertion (matches={n}); leaving it", file=sys.stderr, flush=True)
            return
        ns = {}
        exec(compile(src2, mod.__file__, "exec"), mod.__dict__, ns)
        mod.check_server_args = ns["check_server_args"]
        print("[vp_pdmux] pdmux 'not compatible with overlap schedule' assertion removed", file=sys.stderr, flush=True)

    _OV_T = {"sglang.srt.managers.scheduler": _ov_sched, "sglang.srt.arg_groups.validation_hook": _ov_valid}

    class _OvLoader(_ia.Loader):
        def __init__(self, inner, fn): self.inner, self.fn = inner, fn
        def create_module(self, spec): return self.inner.create_module(spec)
        def exec_module(self, module):
            self.inner.exec_module(module); self.fn(module)

    class _OvFinder(_ia.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            fn = _OV_T.get(name)
            if fn is None:
                return None
            spec = _im.PathFinder.find_spec(name, path)
            if spec is not None and spec.loader is not None:
                spec.loader = _OvLoader(spec.loader, fn)
            return spec

    sys.meta_path.insert(0, _OvFinder())
