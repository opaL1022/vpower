# pyhook42 = pyhook41 + VP_PF_SLACK=1 (two-sided SLO-slack yield): while a PD prefill's GPU work is in flight (GPU event,
# as in pyhook22+), the decode loop decides per step from W = last N decode launch-to-launch intervals (yield gaps in,
# idle gaps out) and the open gap G = now - last launch + step EMA: mean(W) <= ALPHA_LO*K*TSOLO and G <= TAIL -> yield
# (also consecutive steps); mean(W) <= ALPHA_HI*K*TSOLO, max(W) <= TAIL and G <= TAIL -> yield at most every other step
# (= VP_PF_YIELD_K=1); otherwise no yield. TAIL = BETA*TAILM*TSOLO. Inert unless VP_PF_SLACK=1.
# pyhook41 = pyhook40 + VP_PD_ADAPT=4: (ii) "long/short mix" needs both a short (<= 2048) and a long (> 4096) prompt in the last T s;
# (i) a middle chunk is handed off early only once its GPU work is done and no short prompt is waiting.
# pyhook40 = pyhook39 + VP_PD_ADAPT=3: chunk (+ short-first) only if a short prompt (<= 2048 tokens) arrived in the last T s and the prefill queue is below the token threshold.
# pyhook39 = pyhook38 + VP_PD_ADAPT=2: chunk long prompts by default; stop chunking (16,384-token batches) while the prefill queue is long.
# pyhook38 = pyhook37 + VP_PD_ADAPT=1 (chunk only while short prompts wait) + VP_PD_PIPE=1 (a pure middle chunk does not wait for its merge).
# pyhook37 = pyhook36 + VP_PD_FENCE=4: the PD prefill waits only for the allocator update it depends on (deferred page releases are
# concatenated on a side stream; prefill and schedule streams wait for that event), and the chunked-request stash runs on the prefill stream.
# pyhook36 = pyhook35 + VP_PD_CHUNK=<tokens> (chunked prefill inside the PD worker) and VP_PD_SJF=1 (short-prompt-first PD batches with aging).
# pyhook35 = pyhook34 + VP_PD_DEFER=1 (deferred free of req-pool rows / KV slots until the decode step in flight at free time completes; replaces the fence2 wait).
# pyhook33 = pyhook32 + cross-stream record_stream for the whole PD prefill batch/result + explicit waits before the drafter prefill; pyhook32 = pyhook31 + logprob fields on the PD EAGLE prefill result; pyhook31 = pyhook30 + EAGLE native merge order (queue the prefill result), VP_SPEC_SYNC per-step sync, VP_PD_MAXNEW cap; pyhook30 = pyhook29 + VP_SPEC_TRACE (merge / first spec-decode-prep trace)
# pyhook29 = pyhook28 with the drafter prefill moved to the decode loop (decode stream) at merge time; pyhook28 = pyhook27 + draft model runner forced non-pdmux (EAGLE draft graphs under pdmux)
# pyhook27 = pyhook26 + EAGLE/EAGLE3 for the PD prefill (spec worker extend path + draft-state relay); pyhook26 = pyhook25 + spec: PD prefill writes future_map.new_seq_lens_buf; pyhook25 = pyhook23 + ngram spec support for the PD split prefill (next_draft_input); pyhook23 = pyhook22 + VP_SWITCH_US (GIL switch interval)
# pyhook22 = pyhook21 with the yield/pause/power-feedback condition fixed: "prefill in flight" now means its GPU work has not finished (pyhook17-21 used the worker's done flag, which is set right after the CPU launch unless VP_PFLOG makes the worker sync); pyhook21 = pyhook20 + VP_PF_PAUSE (decode paused while a prefill is in flight); pyhook20 = pyhook17 + VP_PF_PWR_W NVML power feedback (decode yields while power >= W and a prefill is in flight); pyhook17 = pyhook16 + prefill-share knobs VP_PF_BOOST / VP_PF_YIELD_K / VP_PF_TRIG (overlap PRIO loop); pyhook16 = pyhook15 + overlap forward_stream follows the stream group (set_dec, for partitioned layouts) + line-buffered VP_PFLOG; pyhook15 = pyhook14 + VP_PFLOG (per-request TTFT breakdown in the overlap loop); pyhook14 = pyhook10b (kernel agent: VP_DEC_ATTN=auto/v6, VP_DG_SMS_TABLE, spread40) + pyhook12/13 (VP_FWDLOG, VP_LOOPLOG, VP_PDMUX_OVERLAP decode-side overlap)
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
_VP_PSTREAMS = {"boost": None}

_layout = os.environ.get("VP_PDMUX_LAYOUT", "")
_probe = os.environ.get("VP_PDMUX_SMIDS", "")
LAYOUTS = {
    "spread": ([8, 9, 10, 11, 12, 13, 14, 15], [0, 1, 2, 3, 4, 5, 6, 7]),
    "conc": ([0, 15, 5, 12, 6, 13, 7, 14], [1, 8, 2, 9, 3, 10, 4, 11]),
    # (same as pyhook11) decode 40 SM (TPC0-3 of GPC 0-4) | prefill 92 SM (the rest + remainder)
    "spread40": ([5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15], [0, 1, 2, 3, 4]),
}
# SM count of every green-context stream this hook creates or sees created (cuda_stream ptr -> SMs); read by the
# VP_DEC_ATTN=auto dispatch below. Streams not listed are treated as whole-GPU.
VP_STREAM_SMS = {}

if _layout or _probe or os.environ.get("VP_DEC_ATTN", "") == "auto":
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
                VP_STREAM_SMS[int(out[0])] = int(sms[0]); VP_STREAM_SMS[int(out[1])] = int(sms[1])
                print(f"[vp_pdmux] layout={_layout} requested ({SM_a},{SM_b}) -> prefill {sms[0]} SMs groups {ga}, "
                      f"decode {sms[1]} SMs groups {gb}", file=sys.stderr, flush=True)
            else:
                sa, sb = _orig(SM_a, SM_b, device_id)
                for _s, _n in ((sa, SM_a), (sb, SM_b)):
                    if _s is not None and _n: VP_STREAM_SMS[int(_s.cuda_stream)] = int(_n)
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
        cur = {"ds": None}

        def set_dec(ds):
            # forward_stream follows the decode stream of the current stream group (partitioned layouts switch
            # between the decode-only group and the split group); consecutive overlapped decode steps on different
            # streams are ordered by a cross-stream wait (step i+1 resolves step i's future token ids).
            if cur["ds"] is ds:
                return
            if cur["ds"] is not None:
                ds.wait_stream(cur["ds"])
            cur["ds"] = ds
            self.forward_stream = ds
            self.forward_stream_ctx = torch.cuda.stream(ds)
            self.tp_worker.model_runner.forward_stream = ds
        set_dec(decode_stream)
        nl = self.model_config.num_hidden_layers
        job = None
        dev = torch.cuda.current_device()
        rq = collections.deque()
        self.result_queue = rq
        last = None
        print("[vp_pdmux] decoupled loop with SGLang overlap schedule on the decode side", file=sys.stderr, flush=True)
        # VP_PFLOG=<csv>: one row per prefilled request with perf_counter timestamps (same clock as SGLang's
        # SchedulerReqTimeStats): created (API server), wq (entered the scheduler wait queue), form0/form1 (prefill
        # batch forming started / done), wstart (worker thread started), gdone (prefill GPU work finished, worker
        # synchronizes on its own event), merge (result processed = first token handed to the detokenizer);
        # gpu_ms = CUDA-event span of the prefill on its stream; n_req/n_tok of that prefill batch; dec_bs = running
        # decode batch size at merge.
        # pyhook17 knobs (prefill share while prefill is queued / in flight):
        #   VP_PF_BOOST=eq|gt  launch the prefill on the boosted-priority stream (see the PRIO stream setup)
        #   VP_PF_YIELD_K=k    while a prefill is in flight, after every k decode steps skip one decode step
        #                      (the loop waits about one decode step, or until the prefill finishes)
        #   VP_PF_TRIG=q       apply the knob only when >= q requests are waiting for prefill (0 = always)
        pf_boost = _VP_PSTREAMS.get("boost")
        pf_k = int(os.environ.get("VP_PF_YIELD_K", "0"))
        pf_trig = int(os.environ.get("VP_PF_TRIG", "0"))
        pf_pause = os.environ.get("VP_PF_PAUSE") == "1"   # pyhook21: decode fully paused while a PD prefill is in flight
        kst = {"since": 0, "t_last": None, "step": 0.015, "yields": 0, "boosts": 0, "plaunch": 0}
        # pyhook42 VP_PF_SLACK=1 (parameters fixed before the run, see pd/MEASURE.md "依 SLO 餘裕讓 prefill"):
        # W = last N decode launch-to-launch intervals (yield gaps included, idle gaps excluded); G = open gap if this step
        # is skipped (now - last launch + step EMA). Tier 1: mean(W) <= ALPHA_LO*K*TSOLO and G <= TAIL -> yield, also on
        # consecutive steps. Tier 2: mean(W) <= ALPHA_HI*K*TSOLO, max(W) <= TAIL, G <= TAIL, previous step not yielded ->
        # yield. Else launch the decode step. TAIL = BETA*TAILM*TSOLO.
        pf_slack = os.environ.get("VP_PF_SLACK") == "1"
        slk_ts = float(os.environ.get("VP_PF_SLACK_TSOLO_MS", "3.61")) / 1e3
        slk_slo = float(os.environ.get("VP_PF_SLACK_K", "7.5")) * slk_ts
        slk_lo = float(os.environ.get("VP_PF_SLACK_ALPHA_LO", "0.5")) * slk_slo
        slk_hi = float(os.environ.get("VP_PF_SLACK_ALPHA_HI", "0.7")) * slk_slo
        slk_tail = float(os.environ.get("VP_PF_SLACK_BETA", "0.5")) * float(os.environ.get("VP_PF_SLACK_TAILM", "25")) * slk_ts
        slk_win = collections.deque(maxlen=int(os.environ.get("VP_PF_SLACK_N", "32")))
        slk = {"yield": 0, "t1": 0, "t2": 0, "deny_mean": 0, "deny_tail": 0, "deny_gap": 0, "deny_short": 0, "deny_consec": 0,
               "prev_act": False}
        if pf_slack:
            print(f"[vp_slack] SLO-slack yield on: window {slk_win.maxlen} steps; tier 1 mean <= {slk_lo*1e3:.2f} ms (consecutive ok); "
                  f"tier 2 mean <= {slk_hi*1e3:.2f} ms and max <= {slk_tail*1e3:.2f} ms (every other step); open gap <= {slk_tail*1e3:.2f} ms",
                  file=sys.stderr, flush=True)

        def slack_ok():
            if len(slk_win) < slk_win.maxlen:
                slk["deny_short"] += 1; return False
            m = sum(slk_win) / len(slk_win)
            if kst["t_last"] is not None and (time.perf_counter() - kst["t_last"]) + kst["step"] > slk_tail:
                slk["deny_gap"] += 1; return False
            if m <= slk_lo:
                slk["t1"] += 1; slk["yield"] += 1; return True
            if m > slk_hi:
                slk["deny_mean"] += 1; return False
            if kst["since"] < 1:
                slk["deny_consec"] += 1; return False
            if max(slk_win) > slk_tail:
                slk["deny_tail"] += 1; return False
            slk["t2"] += 1
            slk["yield"] += 1
            return True
        print(f"[vp_pdmux] prefill-share knobs: boost={'on' if pf_boost is not None else 'off'} yield_k={pf_k} trig={pf_trig}", file=sys.stderr, flush=True)
        # ---- pyhook20: VP_PF_PWR_W=<W> power feedback. A thread reads NVML instant power (field POWER_INSTANT) every
        # VP_PF_PWR_MS ms; while a PD prefill is in flight and the last reading is >= W, the decode loop yields a step
        # (same yield as VP_PF_YIELD_K, at most every other step) so the prefill gets the power budget and the SM
        # clock does not drop. Logs power / SM clock statistics and the yield count.
        pf_pw = float(os.environ.get("VP_PF_PWR_W", "0"))
        pw = {"w": 0.0, "n": 0, "hi": 0, "ck": []}
        if pf_pw > 0:
            import pynvml as _nv
            _nv.nvmlInit()
            _pp = torch.cuda.get_device_properties(dev)
            try:
                _h = _nv.nvmlDeviceGetHandleByPciBusId(f"{_pp.pci_domain_id:08x}:{_pp.pci_bus_id:02x}:{_pp.pci_device_id:02x}.0")
            except Exception:
                _h = _nv.nvmlDeviceGetHandleByIndex(0)
            _per = float(os.environ.get("VP_PF_PWR_MS", "10")) / 1e3

            def _pwr_thread():
                k = 0
                while True:
                    try:
                        v = _nv.nvmlDeviceGetFieldValues(_h, [_nv.NVML_FI_DEV_POWER_INSTANT])[0]
                        pw["w"] = v.value.uiVal / 1e3
                        pw["n"] += 1; pw["hi"] += pw["w"] >= pf_pw
                        k += 1
                        if k % 10 == 0:
                            pw["ck"].append(_nv.nvmlDeviceGetClockInfo(_h, _nv.NVML_CLOCK_SM))
                            if len(pw["ck"]) >= 3000:
                                c = sorted(pw["ck"]); pw["ck"] = []
                                print(f"[vp_pwr] last 3000 clock samples: SM MHz p10 {c[300]} p50 {c[1500]}; power >= {pf_pw:.0f} W in "
                                      f"{pw['hi']/max(1,pw['n']):.1%} of readings; decode yields {kst['yields']}", file=sys.stderr, flush=True)
                    except Exception as _e:
                        print(f"[vp_pwr] {_e!r}", file=sys.stderr, flush=True)
                        return
                    time.sleep(_per)
            threading.Thread(target=_pwr_thread, daemon=True).start()
            print(f"[vp_pwr] power feedback on: yield decode while a prefill is in flight and power >= {pf_pw:.0f} W "
                  f"(NVML instant power every {_per*1e3:.0f} ms)", file=sys.stderr, flush=True)
        spec_sync = os.environ.get("VP_SPEC_SYNC") == "1"
        sstat = {"step": 0, "merged_new": 0}
        if os.environ.get("VP_PD_MAXNEW"):
            self.max_prefill_bs = int(os.environ["VP_PD_MAXNEW"])   # PrefillAdder(max_prefill_bs=...) per PD prefill
            print(f"[vp_spec] PD prefill batches capped at {self.max_prefill_bs} requests", file=sys.stderr, flush=True)
        xstate = {"last_dec_ev": None, "nrec": 0, "fences": 0, "reuse": 0, "inflight_pool": None}
        pd_fence = os.environ.get("VP_PD_FENCE") in ("1", "2", "3", "4")
        pd_fence2 = os.environ.get("VP_PD_FENCE") == "2"
        pd_fence3 = os.environ.get("VP_PD_FENCE") == "3"
        pd_fence4 = os.environ.get("VP_PD_FENCE") == "4"
        alloc_side = torch.cuda.Stream() if pd_fence4 else None
        reuse_chk = os.environ.get("VP_PD_REUSECHK") == "1"
        print(f"[vp_spec] PD prefill fence {os.environ.get('VP_PD_FENCE', 'off')}; coarse WAR barrier {os.environ.get('SGLANG_FORCE_COARSE_WAR_BARRIER', '0')}; req-pool reuse check {'on' if reuse_chk else 'off'}", file=sys.stderr, flush=True)

        def _record_all(obj, stream, depth=0, seen=None):
            """record_stream every CUDA tensor reachable from obj (attributes / lists / dicts, depth <= 3)"""
            if seen is None:
                seen = set()
            if id(obj) in seen or depth > 3:
                return 0
            seen.add(id(obj))
            n = 0
            if isinstance(obj, torch.Tensor):
                if obj.is_cuda:
                    obj.record_stream(stream); return 1
                return 0
            if isinstance(obj, (list, tuple)):
                for x in obj:
                    n += _record_all(x, stream, depth + 1, seen)
                return n
            if isinstance(obj, dict):
                for x in obj.values():
                    n += _record_all(x, stream, depth + 1, seen)
                return n
            d = getattr(obj, "__dict__", None)
            if d is None or type(obj).__module__.startswith(("builtins", "torch")):
                return 0
            if not type(obj).__module__.startswith("sglang"):
                return 0
            for k, x in d.items():
                if k in ("reqs", "tree_cache", "req_to_token_pool", "token_to_kv_pool_allocator", "model_config"):
                    continue
                n += _record_all(x, stream, depth + 1, seen)
            return n
        dex = []   # pyhook29: (event, event, n_req, n_tok) of each drafter prefill run by the decode loop
        pflog = None
        if os.environ.get("VP_PFLOG"):
            pflog = open(os.environ["VP_PFLOG"], "w", buffering=1)
            pflog.write("created,wq,form0,form1,wstart,gdone,merge,gpu_ms,n_req,n_tok,dec_bs,in_len\n")

        def worker(j):
            try:
                torch.cuda.set_device(dev)
                _VP_TL.no_overlap = True
                with torch.inference_mode(), torch.cuda.stream(j["stream"]):
                    set_status(True)
                    j["wstart"] = time.perf_counter()
                    if pflog is not None:
                        j["e0"] = torch.cuda.Event(enable_timing=True); j["e0"].record(j["stream"])
                    b = j["batch"]
                    b.split_forward_count = nl - b.split_index
                    if (not b.spec_algorithm.is_none()) and (not b.spec_algorithm.is_ngram()):
                        # pyhook27: EAGLE / EAGLE3 -- run the PD prefill through the spec worker's extend path (target
                        # prefill with hidden-state capture, then the drafter's draft-extend), i.e. what SGLang's
                        # overlap run_batch does for an extend batch, then relay the draft state the way that path
                        # does: future_map.stash(req_pool_indices, from_draft_input(...)) via _relay_forward_payload,
                        # new_seq_lens_buf row (pool-indexed; spec v2 reads it at the first decode step), and
                        # batch.spec_info = next_draft_input with future_indices = req_pool_indices.
                        # pyhook29: the prefill worker runs only the TARGET prefill (hidden-state capture FULL). The drafter's
                        # draft-extend, the relay and spec_info are done by the decode loop on the decode stream at merge
                        # time (drafter = decode phase; no concurrent use of the drafter from two threads).
                        from sglang.srt.managers.overlap_utils import resolve_forward_inputs as _rfi
                        from sglang.srt.model_executor.forward_batch_info import ForwardMode as _FM, CaptureHiddenMode as _CHM
                        self.forward_ct += 1
                        b.forward_iter = self.forward_ct
                        b.launch_ts = time.monotonic()
                        b.after_idle_gap = False
                        _fm = b.forward_mode
                        b.forward_mode = _FM.EXTEND
                        _rfi(b, self.future_map)
                        r = self.model_worker.target_worker.forward_batch_generation(b, capture_hidden_mode=_CHM.FULL)
                        b.forward_mode = _fm
                        j["eagle"] = (r.logits_output.hidden_states, r.next_token_ids)
                        # what run_batch fills for logprob / hidden-state requests (scheduler.py ~4188-4204)
                        if b.return_logprob or b.return_hidden_states:
                            r.extend_input_len_per_req = [q.extend_range.length if q.extend_range is not None else 0 for q in b.reqs]
                        else:
                            r.extend_input_len_per_req = None
                        r.extend_logprob_start_len_per_req = b.extend_logprob_start_lens if b.return_logprob else None
                        self._copy_auxiliary_output_to_cpu(b, r)
                    else:
                        r = self.run_batch(b)
                    b.split_index = nl
                    b.split_prefill_finished = True
                    # pyhook26: spec v2 decode reads seq_lens from future_map.new_seq_lens_buf (pool-indexed) at the
                    # first decode step; SGLang fills it via on_publish in the spec worker, which the PD split prefill
                    # bypasses. Write the row directly on the prefill stream (not publish(): that would re-record the
                    # shared publish_ready event the decode stream waits on). The merge happens only after the prefill
                    # stream's event completes, so the decode stream sees it.
                    if not b.spec_algorithm.is_none():
                        self.future_map.new_seq_lens_buf[b.req_pool_indices] = b.seq_lens.to(self.future_map.new_seq_lens_buf.dtype)
                    r.copy_done = torch.cuda.Event()
                    r.copy_to_cpu(return_logprob=b.return_logprob, return_hidden_states=b.return_hidden_states)
                    r.copy_done.record(j["stream"])
                    j["res"] = r
                    j["ev"] = j["stream"].record_event()
                    if pflog is not None:
                        j["e1"] = torch.cuda.Event(enable_timing=True); j["e1"].record(j["stream"])
                        j["e1"].synchronize(); j["gdone"] = time.perf_counter()
            except BaseException as e:
                j["err"] = e
            j["done"].set()

        def pop_and_process():
            tb, tr = rq.popleft()
            self.process_batch_result(tb, tr)

        # pyhook35 VP_PD_DEFER=1 ("deferred free", replaces the fence2 wait): req-pool rows and KV slots freed by the
        # scheduler (finished requests, spec over-allocation trims) are not handed back to the allocators at once. Each
        # free is tagged with an event recorded on the decode stream at free time -- i.e. behind the decode step that is
        # still in flight and still reads / writes those rows and slots -- and released only once that event has
        # completed (polled at the top of every loop iteration). A PD prefill formed on its own stream therefore never
        # receives a row / slot that in-flight decode work still uses, and needs no wait on the decode stream.
        pd_defer = os.environ.get("VP_PD_DEFER") == "1"
        pd_chunk = int(os.environ.get("VP_PD_CHUNK", "0"))
        pd_adapt = os.environ.get("VP_PD_ADAPT") == "1"
        pd_adapt2 = os.environ.get("VP_PD_ADAPT") == "2"
        pd_adapt3 = os.environ.get("VP_PD_ADAPT") in ("3", "4")
        pd_adapt4 = os.environ.get("VP_PD_ADAPT") == "4"
        adapt_long = int(os.environ.get("VP_PD_ADAPT_LONG", "4096"))
        adapt_T = float(os.environ.get("VP_PD_ADAPT_T", "2.0"))
        adapt_log = open(os.environ["VP_PD_ADAPT_LOG"], "w", buffering=1) if os.environ.get("VP_PD_ADAPT_LOG") else None
        if adapt_log is not None:
            adapt_log.write("t,decision,last_short_age_s,queue_tokens,n_waiting,batch_reqs,batch_tokens\n")
        adapt_tok = int(os.environ.get("VP_PD_ADAPT_QTOK", str(2 * 16384)))
        pd_pipe = os.environ.get("VP_PD_PIPE") == "1"
        adapt_short = int(os.environ.get("VP_PD_ADAPT_SHORT", "2048"))
        adapt_wait = float(os.environ.get("VP_PD_ADAPT_WAIT_MS", "0"))
        mid_q = collections.deque()
        print(f"[vp_chunk] adaptive chunking {'on' if pd_adapt else 'off'} (short <= {adapt_short} tokens waiting >= {adapt_wait:.0f} ms); "
              f"middle chunks skip the merge {'on' if pd_pipe else 'off'}", file=sys.stderr, flush=True)
        pd_sjf = os.environ.get("VP_PD_SJF") == "1"
        sjf_age = float(os.environ.get("VP_PD_SJF_AGE_MS", "500"))
        sjf_short = int(os.environ.get("VP_PD_SJF_SHORT", "2048"))
        if pd_chunk > 0:
            self.chunked_prefill_size = pd_chunk
        print(f"[vp_chunk] PD prefill chunk {pd_chunk or 'off'}; short-first {'on' if pd_sjf else 'off'} (short <= {sjf_short} tokens, aging {sjf_age:.0f} ms)", file=sys.stderr, flush=True)
        dfr = {"q": collections.deque(), "n": 0, "rows": 0, "kv_calls": 0, "max_pend_rows": 0, "max_pend_tok": 0,
               "pend_rows": 0, "pend_tok": 0, "flush": 0}
        if pd_defer:
            _rtp = self.req_to_token_pool
            _kva = self.token_to_kv_pool_allocator
            _orig_free_rows = _rtp.free_rows

            def _tag():
                ev = torch.cuda.Event()
                ev.record(self.forward_stream)
                return ev

            def free_rows_deferred(indices):
                idx = list(indices)
                dfr["q"].append((_tag(), "rows", idx)); dfr["n"] += 1; dfr["rows"] += len(idx)
                dfr["pend_rows"] += len(idx); dfr["max_pend_rows"] = max(dfr["max_pend_rows"], dfr["pend_rows"])

            # KV: SGLang 0.5.19 frees through free() / free_segments() -> free_segment(); the paged allocator's common
            # sink is _release_page_ids(*page_id_tensors) (when no free group is open), so defer there.
            _kv_sink = "_release_page_ids" if hasattr(_kva, "_release_page_ids") else "free"
            _orig_kv_free = getattr(_kva, _kv_sink)
            _ps = int(getattr(_kva, "page_size", 1) or 1)

            def kv_free_deferred(*a, **k):
                try:
                    nt = sum(int(t.numel()) for t in a) * (_ps if _kv_sink == "_release_page_ids" else 1)
                except Exception:
                    nt = 0
                if pd_fence4:
                    # also remember where the page-id tensors were produced (current = schedule stream)
                    k = dict(k); k["__vp_ev_s"] = torch.cuda.current_stream().record_event()
                dfr["q"].append((_tag(), "kv", (a, k, nt))); dfr["n"] += 1; dfr["kv_calls"] += 1
                dfr["pend_tok"] += nt; dfr["max_pend_tok"] = max(dfr["max_pend_tok"], dfr["pend_tok"])

            def _ready(item):
                ev, kind, x = item
                if not ev.query():
                    return False
                return kind != "kv" or "__vp_ev_s" not in x[1] or x[1]["__vp_ev_s"].query()

            def flush_deferred(force=False):
                q = dfr["q"]; kv_done = False
                while q and (force or _ready(q[0])):
                    ev, kind, x = q.popleft()
                    if force:
                        ev.synchronize()
                    if kind == "rows":
                        _orig_free_rows(x); dfr["pend_rows"] -= len(x)
                    else:
                        kw = dict(x[1]); evs = kw.pop("__vp_ev_s", None)
                        if pd_fence4:
                            if force and evs is not None:
                                evs.synchronize()
                            # pyhook37: release on the side stream; its inputs are complete (both events done)
                            with torch.cuda.stream(alloc_side):
                                _orig_kv_free(*x[0], **kw)
                            for t in x[0]:
                                if isinstance(t, torch.Tensor) and t.is_cuda:
                                    t.record_stream(alloc_side)
                            kv_done = True
                        else:
                            _orig_kv_free(*x[0], **kw)
                        dfr["pend_tok"] -= x[2]
                    dfr["flush"] += 1
                if kv_done:
                    _e = alloc_side.record_event()
                    torch.cuda.current_stream().wait_event(_e)    # decode-side allocations read the new free_pages
                    for _nm in ("free_pages", "release_pages"):
                        _t = getattr(_kva, _nm, None)
                        if isinstance(_t, torch.Tensor) and _t.is_cuda:
                            _t.record_stream(torch.cuda.current_stream())
                    xstate["alloc_ev"] = _e

            _rtp.free_rows = free_rows_deferred
            setattr(_kva, _kv_sink, kv_free_deferred)
            print(f"[vp_defer] deferred free on: req-pool rows (free_rows) and KV pages ({type(_kva).__name__}.{_kv_sink}, page size {_ps}) "
                  "return to the allocators after the decode step in flight at free time completes", file=sys.stderr, flush=True)
        else:
            def flush_deferred(force=False):
                return

        while True:
            set_status(False)
            flush_deferred()
            self.process_input_requests(self.request_receiver.recv_requests())
            running_batch = self.running_batch
            if job is None:
                _f0 = time.perf_counter()
                # pyhook34 VP_PD_FENCE=1: the prefill batch formed here can be handed req-pool rows / KV slots that
                # processing the previous decode result just freed, while the decode step launched last (still in
                # flight on the decode stream) contains those finished requests and still reads / writes them. In
                # SGLang's single-stream overlap the reuse is ordered by the stream; here the prefill runs on its own
                # stream, so make the prefill stream wait for the last decode launch before any prefill work
                # (batch prep included) is enqueued.
                # VP_PD_FENCE=2: a fresh event on the decode (forward) stream at this point, i.e. behind every decode-side
                # launch so far (delayed sample, merge-time drafter prefill included), and the schedule stream too.
                if pd_fence4:
                    # pyhook37: wait only for the last allocator update (side-stream event), not the whole schedule stream
                    if xstate.get("alloc_ev") is not None:
                        prefill_stream.wait_event(xstate["alloc_ev"])
                    for _nm in ("free_pages", "release_pages"):
                        _t = getattr(self.token_to_kv_pool_allocator, _nm, None)
                        if isinstance(_t, torch.Tensor) and _t.is_cuda:
                            _t.record_stream(prefill_stream)
                    xstate["fences"] += 1
                elif pd_fence3:
                    # pyhook35 VP_PD_FENCE=3: wait only for the schedule stream (allocator free_pages / batch-prep tensors
                    # are produced there), not for the decode stream; meant to be used with VP_PD_DEFER=1.
                    prefill_stream.wait_stream(torch.cuda.current_stream())
                    # the prefill's allocation reads the allocator's free_pages / release_pages on the prefill stream;
                    # mark their storage as used there so the caching allocator cannot recycle it on the schedule stream
                    # (torch.cat in a later release makes a new tensor and drops the old one) before those reads finish.
                    for _nm in ("free_pages", "release_pages"):
                        _t = getattr(self.token_to_kv_pool_allocator, _nm, None)
                        if isinstance(_t, torch.Tensor) and _t.is_cuda:
                            _t.record_stream(prefill_stream)
                    xstate["fences"] += 1
                elif pd_fence2:
                    _fe = self.forward_stream.record_event()
                    prefill_stream.wait_event(_fe)
                    prefill_stream.wait_stream(torch.cuda.current_stream())   # the scheduler's schedule_stream
                    xstate["fences"] += 1
                elif pd_fence and xstate.get("last_dec_ev") is not None:
                    prefill_stream.wait_event(xstate["last_dec_ev"])
                    xstate["fences"] += 1
                _ev0 = xstate.get("last_dec_ev")
                _pre_done = _ev0 is not None and _ev0.query()   # pyhook35: last decode step already finished before this prefill formed
                # pyhook38: adaptive chunking -- chunk (and short-first) only while short prompts are waiting
                _sjf_now = pd_sjf
                if pd_adapt3 and pd_chunk > 0:
                    # pyhook40: is the load a long/short mix right now? (recent short arrival = the mix indicator,
                    # not a prediction of the next request) -- and is the prefill queue below the capacity threshold?
                    _now3 = time.perf_counter(); _wt = 0
                    for q in self.waiting_queue:
                        _l = len(q.origin_input_ids)
                        _t = getattr(q.time_stats, "wait_queue_entry_time", 0.0) or 0.0
                        if _l <= adapt_short:
                            if _t > xstate.get("last_short_t", -1e9):
                                xstate["last_short_t"] = _t
                        elif _l > adapt_long:
                            if _t > xstate.get("last_long_t", -1e9):
                                xstate["last_long_t"] = _t
                        _wt += _l
                    _age = _now3 - xstate.get("last_short_t", -1e9)
                    _agel = _now3 - xstate.get("last_long_t", -1e9)
                    if pd_adapt4:
                        # pyhook41 (ii): a long/short mix = both a short and a long prompt arrived in the last T s
                        _on = (_age <= adapt_T) and (_agel <= adapt_T) and (_wt < adapt_tok)
                    else:
                        _on = (_age <= adapt_T) and (_wt < adapt_tok)
                    self.chunked_prefill_size = pd_chunk if _on else (self.max_prefill_tokens if self.chunked_req is not None else None)
                    _sjf_now = pd_sjf and _on
                    xstate["dec_now"] = "chunk" if _on else "whole"; xstate["dec_info"] = (min(_age, 9999.0), _wt, len(self.waiting_queue))
                elif pd_adapt2 and pd_chunk > 0:
                    # pyhook39: chunk (+ short-first) unless the prefill queue is long: waiting prefill tokens >= adapt_tok
                    # means prefill capacity is (nearly) saturated, where per-chunk fixed costs would cut throughput.
                    _wt = 0
                    for q in self.waiting_queue:
                        try:
                            _wt += max(0, len(q.origin_input_ids) - len(q.prefix_indices if q.prefix_indices is not None else ()))
                        except Exception:
                            _wt += len(q.origin_input_ids)
                    _on = _wt < adapt_tok
                    self.chunked_prefill_size = pd_chunk if _on else (self.max_prefill_tokens if self.chunked_req is not None else None)
                    _sjf_now = pd_sjf and _on
                    xstate["dec_now"] = "chunk" if _on else "whole"
                elif pd_adapt and pd_chunk > 0:
                    _now0 = time.perf_counter()
                    _sw = any(len(q.origin_input_ids) <= adapt_short and
                              (_now0 - getattr(q.time_stats, "wait_queue_entry_time", _now0)) * 1e3 >= adapt_wait
                              for q in self.waiting_queue)
                    # no short prompt waiting: batch whole requests (no chunk limit); an unfinished chunked request still
                    # needs a numeric chunk size (add_chunked_req), so it continues with the full batch budget
                    self.chunked_prefill_size = pd_chunk if _sw else (self.max_prefill_tokens if self.chunked_req is not None else None)
                    _sjf_now = pd_sjf and _sw
                    xstate["adapt_on" if _sw else "adapt_off"] = xstate.get("adapt_on" if _sw else "adapt_off", 0) + 1
                # pyhook36: short-prompt-first ordering and parking of an unfinished long (chunked) request
                _parked = None; _saved = None
                if _sjf_now and self.waiting_queue:
                    _now = time.perf_counter()
                    def _age(q):
                        try:
                            return (_now - q.time_stats.wait_queue_entry_time) * 1e3
                        except Exception:
                            return 0.0
                    _aged = [q for q in self.waiting_queue if _age(q) > sjf_age]
                    _rest = sorted([q for q in self.waiting_queue if _age(q) <= sjf_age], key=lambda q: len(q.origin_input_ids))
                    self.waiting_queue = _aged + _rest
                    _shorts = [q for q in self.waiting_queue if len(q.origin_input_ids) <= sjf_short]
                    if (self.chunked_req is not None and _shorts and
                            (time.perf_counter() - xstate.get("park_t0", time.perf_counter())) * 1e3 <= sjf_age):
                        # let waiting short prompts run before the next chunk of the long one: form a batch of whole
                        # short requests only (no chunking, at most one chunk budget of tokens)
                        xstate.setdefault("park_t0", time.perf_counter())
                        _parked = self.chunked_req; self.chunked_req = None
                        _saved = (self.waiting_queue, self.chunked_prefill_size, self.max_prefill_tokens)
                        self.waiting_queue = list(_shorts)
                        self.chunked_prefill_size = None; self.max_prefill_tokens = pd_chunk or self.max_prefill_tokens
                        xstate["parks"] = xstate.get("parks", 0) + 1
                    elif self.chunked_req is None:
                        xstate.pop("park_t0", None)
                with torch.cuda.stream(prefill_stream):
                    set_status(True)
                    created, running_batch = self.update_split_prefill_batch(0, running_batch=running_batch)
                    self.running_batch = running_batch
                set_status(False)
                if _parked is not None:
                    _used = set(id(q) for q in self.waiting_queue)
                    _wq, self.chunked_prefill_size, self.max_prefill_tokens = _saved
                    _taken = set(id(q) for q in _shorts) - _used          # shorts admitted into the batch
                    self.waiting_queue = [q for q in _wq if id(q) not in _taken]
                    assert self.chunked_req is None, "a short got chunked while a long request was parked"
                    self.chunked_req = _parked
                if created and (pd_adapt2 or pd_adapt3):
                    _k = "batches_" + xstate.get("dec_now", "chunk")
                    xstate[_k] = xstate.get(_k, 0) + 1
                    if adapt_log is not None and pd_adapt3:
                        try:
                            _a, _w, _n = xstate.get("dec_info", (0, 0, 0)); _b = self.split_prefill_batch
                            adapt_log.write(f"{time.perf_counter():.4f},{xstate['dec_now']},{_a:.3f},{_w},{_n},{len(_b.reqs)},"
                                            f"{sum(int(x) for x in _b.extend_lens) if getattr(_b, 'extend_lens', None) is not None else -1}\n")
                        except Exception as _e:
                            adapt_log.write(f"err {_e!r}\n")
                if created:
                    try:
                        _cr = self.chunked_req
                        xstate["chunk_batches"] = xstate.get("chunk_batches", 0) + (1 if (_cr is not None and _cr in self.split_prefill_batch.reqs) else 0)
                    except Exception:
                        pass
                if created and reuse_chk and xstate.get("inflight_pool"):
                    # pyhook34 VP_PD_REUSECHK=1: count prefills whose req-pool rows are still used by the in-flight decode step
                    try:
                        _new = set(self.split_prefill_batch.req_pool_indices_cpu.tolist())
                        _hit = _new & xstate["inflight_pool"]
                        # pyhook35: a row of the last-launched decode step is only a hazard while that step is still
                        # running on the GPU; once its event has completed, reusing the row is safe.
                        if _hit and _pre_done:
                            xstate["reuse_done"] = xstate.get("reuse_done", 0) + 1
                            _hit = set()
                        if _hit:
                            xstate["reuse"] += 1
                            if xstate["reuse"] <= 5:
                                print(f"[vp_reuse] prefill got req-pool rows {sorted(_hit)} that the in-flight decode step "
                                      f"still uses (fence {'on' if pd_fence else 'off'})", file=sys.stderr, flush=True)
                    except Exception as _e:
                        print(f"[vp_reuse] {_e!r}", file=sys.stderr, flush=True)
                if created:
                    stream_idx, (prefill_stream, _ds) = self.adjust_stream_groups(running_batch=running_batch); set_dec(_ds)
                    _st = prefill_stream
                    kst["plaunch"] += 1
                    if pf_boost is not None and len(self.waiting_queue) >= pf_trig:
                        pf_boost.wait_stream(prefill_stream)  # batch prep was enqueued on the normal prefill stream
                        _st = pf_boost
                        kst["boosts"] += 1
                    job = {"batch": self.split_prefill_batch, "stream": _st, "done": threading.Event(),
                           "form0": _f0, "form1": time.perf_counter()}
                    if kst["plaunch"] % 200 == 0:
                        if pf_slack:
                            _w = list(slk_win)
                            print(f"[vp_slack] prefill launches {kst['plaunch']} slack yields {slk['yield']} (tier 1 {slk['t1']} tier 2 {slk['t2']}) "
                                  f"denied: mean {slk['deny_mean']} tail {slk['deny_tail']} open-gap {slk['deny_gap']} consecutive {slk['deny_consec']} "
                                  f"short-window {slk['deny_short']}; window now mean "
                                  f"{(sum(_w)/max(1,len(_w)))*1e3:.2f} ms max {(max(_w) if _w else 0)*1e3:.2f} ms", file=sys.stderr, flush=True)
                        print(f"[vp_pdmux] prefill launches {kst['plaunch']} boosted {kst['boosts']} decode yields {kst['yields']} "
                              f"chunk batches {xstate.get('chunk_batches', 0)} parks {xstate.get('parks', 0)} pipelined mid chunks {xstate.get('pipe', 0)} adaptive on/off {xstate.get('adapt_on', 0)}/{xstate.get('adapt_off', 0)} batches formed chunk-mode/whole-mode {xstate.get('batches_chunk', 0)}/{xstate.get('batches_whole', 0)} fences {xstate['fences']} req-pool reuse hits {xstate['reuse']} (step still running; reuse after the step finished: "
                              f"{xstate.get('reuse_done', 0)})", file=sys.stderr, flush=True)
                        if pd_defer:
                            print(f"[vp_defer] deferred frees {dfr['n']} (row frees {dfr['rows']}, KV free calls {dfr['kv_calls']}); "
                                  f"released {dfr['flush']}; pending now rows {dfr['pend_rows']} KV tokens {dfr['pend_tok']}; "
                                  f"max pending rows {dfr['max_pend_rows']} KV tokens {dfr['max_pend_tok']} "
                                  f"(KV pool {getattr(self, 'max_total_num_tokens', '?')})", file=sys.stderr, flush=True)
                    _VP_INFLIGHT[0] = 1
                    threading.Thread(target=worker, args=(job,), daemon=True).start()
            # pyhook38 VP_PD_PIPE=1: a pure middle chunk (its batch holds only the unfinished chunked request) does not wait
            # for its merge: once its worker has launched everything, it moves to mid_q (processed in order once its GPU work
            # is done, incl. the EAGLE drafter prefill) and the next chunk of the same request is formed at once.
            if (pd_pipe and job is not None and job["done"].is_set() and "err" not in job and not job.get("mid")
                    and self.chunked_req is not None and len(job["batch"].reqs) == 1
                    and job["batch"].reqs[0] is self.chunked_req
                    and (not pd_adapt4 or (job["ev"].query()
                         and not any(len(q.origin_input_ids) <= adapt_short for q in self.waiting_queue)))):
                # pyhook41 (i): hand off early only once this chunk's GPU work is done (short prompts that arrived during
                # it are visible) and none is waiting; otherwise take the normal merge path so a waiting short prompt
                # can be parked in before the next chunk.
                job["mid"] = True
                if pd_fence4:
                    with torch.cuda.stream(prefill_stream):
                        self.stash_chunked_request(self.chunked_req)
                else:
                    self.stash_chunked_request(self.chunked_req)
                mid_q.append(job); job = None; self.split_prefill_batch = None
                xstate["pipe"] = xstate.get("pipe", 0) + 1
                continue
            # merge order: jobs in mid_q (older chunks) are processed before the in-flight batch
            _mj_saved = "none"
            if mid_q:
                _mj_saved = job
                # pyhook39: a mid chunk's EAGLE drafter prefill runs eagerly on this thread and uses the global forward
                # context; it must not overlap the prefill worker of the next chunk (866805: radix attention saw a None
                # forward batch inside the worker's breakable prefill graph). Process it only while no worker is running.
                _free = job is None or job["done"].is_set()
                job = mid_q.popleft() if (mid_q[0]["ev"].query() and _free) else None
            # merge a finished prefill before forming the next decode batch
            if job is not None and job["done"].is_set():
                if "err" in job:
                    raise job["err"]
                if job["ev"].query():
                    b = job["batch"]
                    if job.get("eagle") is not None:
                        _hs, _nt = job.pop("eagle")
                        dw = self.model_worker.draft_worker
                        from sglang.srt.speculative import eagle_worker_v2 as _ew
                        from sglang.srt.model_executor.forward_batch_info import ForwardMode as _FM
                        with self.forward_stream_ctx:
                            # pyhook33: (1) the decode stream waits for the prefill stream and for the last decode
                            # (verify) launch explicitly; (2) every CUDA tensor of the prefill batch / result made on the
                            # prefill stream is marked as used by the decode stream (record_stream), so the caching
                            # allocator cannot hand its block back to the prefill stream while decode kernels still read it.
                            _dsx = self.forward_stream
                            _dsx.wait_stream(job["stream"])
                            if xstate.get("last_dec_ev") is not None:
                                _dsx.wait_event(xstate["last_dec_ev"])
                            _nrec = _record_all(b, _dsx) + _record_all(job["res"], _dsx)
                            xstate["nrec"] = _nrec
                            _de0 = torch.cuda.Event(enable_timing=True); _de0.record()
                            _fm = b.forward_mode
                            b.forward_mode = _FM.EXTEND
                            with dw.draft_tp_context(dw.draft_runner.tp_group), _ew.speculative_moe_backend_context(), \
                                    _ew.speculative_moe_a2a_backend_context():
                                _ndi = dw._draft_extend_for_prefill(b, _hs, _nt, None)
                            # native path: the prefill batch is processed and merged as EXTEND (spec v2 result
                            # processing / merge bookkeeping keys off it); our split-prefill batch was SPLIT_PREFILL
                            b.forward_mode = _FM.EXTEND
                            r_ = job["res"]
                            r_.next_draft_input = _ndi
                            self._relay_forward_payload(b, b.req_pool_indices, r_)
                            b.spec_info = _ndi
                            b.spec_info.future_indices = b.req_pool_indices
                            b.spec_info.future_dsa_topk_indices_available = getattr(_ndi, "dsa_topk_indices", None) is not None
                            b.input_ids = None
                            _de1 = torch.cuda.Event(enable_timing=True); _de1.record()
                            # tensors made on the prefill stream and read here on the decode stream: keep the caching
                            # allocator from handing their blocks back to the prefill stream before these reads finish
                            _hs.record_stream(self.forward_stream); _nt.record_stream(self.forward_stream)
                        dex.append((_de0, _de1, len(b.reqs), int(_hs.shape[0])))
                        job["native_order"] = True
                        if len(dex) >= 100:
                            _w = []
                            for _a, _b2, _n, _t in dex:
                                _b2.synchronize(); _w.append((_a.elapsed_time(_b2), _n, _t))
                            dex.clear()
                            _ms = sorted(x[0] for x in _w)
                            print(f"[vp_spec] drafter prefill on the decode stream (last 100 merges): GPU ms p50 {_ms[50]:.3f} p90 {_ms[90]:.3f} max {_ms[-1]:.3f}; "
                                  f"tokens p50 {sorted(x[2] for x in _w)[50]}; tensors record_stream-ed at the last merge {xstate['nrec']}", file=sys.stderr, flush=True)
                    if job.get("native_order"):
                        # pyhook31: native overlap order -- merge now (new requests still have 0 output tokens), queue
                        # the prefill result; it is processed after the next decode launch (pop loop below).
                        rq.append((b.copy(), job["res"]))   # snapshot as EXTEND (native queues batch.copy() at launch);
                                                             # b itself may become the running batch and turn DECODE
                        sstat["merged_new"] += len(b.reqs)
                    else:
                        self.process_batch_result(b, job["res"])
                    if pflog is not None:
                        _tm = time.perf_counter()
                        try:
                            _g = job["e0"].elapsed_time(job["e1"])
                            _nt = sum(len(r.origin_input_ids) for r in b.reqs)
                            _db = 0 if self.running_batch is None else self.running_batch.batch_size()
                            for r in b.reqs:
                                ts = r.time_stats
                                pflog.write(f"{ts.created_time:.6f},{ts.wait_queue_entry_time:.6f},{job['form0']:.6f},{job['form1']:.6f},"
                                            f"{job['wstart']:.6f},{job['gdone']:.6f},{_tm:.6f},{_g:.3f},{len(b.reqs)},{_nt},{_db},{len(r.origin_input_ids)}\n")
                        except Exception as _e:
                            print(f"[vp_pflog] {_e!r}", file=sys.stderr, flush=True)
                    running_batch = self.running_batch
                    # pyhook36: an unfinished chunked request stays out of the decode batch (native
                    # get_next_batch_to_run: stash its KV as prefix, filter it from the prefill batch before merging)
                    if job.get("mid"):
                        b.filter_batch(chunked_req_to_exclude=list(b.reqs))   # pyhook38: a middle chunk merges nothing
                    elif self.chunked_req is not None and self.chunked_req in b.reqs:
                        if pd_fence4:
                            # the stashed prefix is read by the next chunk on the prefill stream: produce it there
                            with torch.cuda.stream(prefill_stream):
                                self.stash_chunked_request(self.chunked_req)
                        else:
                            self.stash_chunked_request(self.chunked_req)
                        b.filter_batch(chunked_req_to_exclude=[self.chunked_req])
                    if b.is_empty():
                        pass
                    elif running_batch and not running_batch.is_empty():
                        running_batch.merge_batch(b)
                    else:
                        running_batch = b
                    self.running_batch = running_batch
                    if not job.get("mid"):
                        self.split_prefill_batch = None
                        _VP_INFLIGHT[0] = 0
                    job = None
                    stream_idx, (prefill_stream, _ds) = self.adjust_stream_groups(running_batch=running_batch); set_dec(_ds)
            if _mj_saved != "none":
                job = _mj_saved          # pyhook38: back to the in-flight batch (if any) after a mid_q entry
            if (((pf_k > 0 and kst["since"] >= pf_k) or (pf_pw > 0 and pw["w"] >= pf_pw and kst["since"] >= 1) or pf_pause
                    or pf_slack)
                    and job is not None and not (job["done"].is_set() and job["ev"].query())
                    and len(self.waiting_queue) >= pf_trig and self.running_batch is not None
                    and not self.running_batch.is_empty()
                    and (not pf_slack or (pf_k > 0 and kst["since"] >= pf_k) or pf_pause or slack_ok())):
                # yield one decode step to the in-flight prefill (before update_running_batch, which prepares the
                # next decode step's seq lens / KV slots and must be followed by a launch)
                kst["since"] = 0
                kst["yields"] += 1
                slk["prev_act"] = True
                if rq:
                    pop_and_process()
                _te = time.perf_counter() + min(0.05, kst["step"])
                while time.perf_counter() < _te and not (job["done"].is_set() and job["ev"].query()):
                    time.sleep(0.0003)
                last = None
                continue
            running_batch = self.update_running_batch(self.running_batch)
            self.running_batch = running_batch
            batch = running_batch if (running_batch and not running_batch.is_empty()) else None
            res = None
            if batch is not None:
                _tn = time.perf_counter()
                if kst["t_last"] is not None:
                    kst["step"] = 0.9 * kst["step"] + 0.1 * min(0.1, _tn - kst["t_last"])
                    if pf_slack and slk["prev_act"]:
                        slk_win.append(_tn - kst["t_last"])
                kst["t_last"] = _tn
                slk["prev_act"] = True
                kst["since"] = kst["since"] + 1 if job is not None else 0
                res = self.run_batch(batch)
                self._apply_war_barrier()
                rq.append((batch.copy(), res))
                xstate["last_dec_ev"] = self.forward_stream.record_event()
                if reuse_chk:
                    try:
                        xstate["inflight_pool"] = set(batch.req_pool_indices_cpu.tolist())
                    except Exception:
                        xstate["inflight_pool"] = None
                if spec_sync:
                    sstat["step"] += 1
                    try:
                        torch.cuda.synchronize()
                    except Exception as _e:
                        print(f"[vp_sync] FIRST FAILING STEP {sstat['step']}: decode bs {batch.batch_size()} "
                              f"new requests merged since the previous good step {sstat['merged_new']} "
                              f"forward_mode {batch.forward_mode}: {_e!r}", file=sys.stderr, flush=True)
                        raise
                    sstat["merged_new"] = 0
            if batch is None:
                slk["prev_act"] = False   # pyhook42: an idle gap is not a TBT sample
            if last is not None and rq and (batch is None or len(rq) > 1):
                pop_and_process()
                while batch is not None and len(rq) > 1:
                    pop_and_process()
            elif batch is None and job is None and not rq and not mid_q:
                flush_deferred(force=True)   # pyhook35: idle self-checks count free KV; nothing is in flight here
                self.on_idle()
            elif batch is None and job is not None:
                job["done"].wait(0.0005)
            elif batch is None and mid_q:
                time.sleep(0.0003)           # pyhook38: only pipelined middle chunks in flight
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
                        # VP_PF_BOOST (pyhook17): eq -> an extra prefill stream at the decode priority; gt -> decode one
                        # level below the top, the extra prefill stream at the top (prefill above decode). Streams are
                        # created up front; the loop picks the stream per prefill launch.
                        _bm = os.environ.get("VP_PF_BOOST", "off")
                        _dprio = hi + 1 if _bm == "gt" else hi
                        _ps, _ds = torch.cuda.Stream(gpu_id, priority=lo), torch.cuda.Stream(gpu_id, priority=_dprio)
                        _VP_PSTREAMS["boost"] = torch.cuda.Stream(gpu_id, priority=hi) if _bm in ("eq", "gt") else None
                        print(f"[vp_pdmux] overlap PRIO streams: prefill {lo}, decode {_dprio}, boosted prefill "
                              f"{hi if _VP_PSTREAMS['boost'] is not None else 'none'} (VP_PF_BOOST={_bm})", file=sys.stderr, flush=True)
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
            # pyhook25: ngram speculative decoding -- the split prefill bypasses NGRAMWorker, which on an extend batch
            # builds the next draft input (accept_tokens[:, 0] = sampled token, accept_lens = 1, new_seq_lens). Build the
            # same here so the scheduler relays it (future_map) and the merged decode batch carries spec_info.
            sa = getattr(batch, "spec_algorithm", None)
            if sa is not None and sa.is_ngram():
                from sglang.srt.speculative.ngram_info import NgramVerifyInput
                import torch as _t
                D = int(self.model_runner.server_args.speculative_num_draft_tokens)
                bs = len(batch.reqs)
                acc = _t.zeros(bs, D, dtype=_t.int32, device=next_token_ids.device)
                acc[:, 0] = next_token_ids
                res.next_draft_input = NgramVerifyInput(draft_token_num=D, new_seq_lens=batch.seq_lens.clone(),
                                                        accept_tokens=acc.flatten(),
                                                        accept_lens=_t.ones(bs, dtype=_t.int32, device=next_token_ids.device))
                res.next_draft_input.future_indices = batch.req_pool_indices
                batch.spec_info = res.next_draft_input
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
# VP_DEC_ATTN=v6 uses the CUDA v6 kernel (vp_dec_attn.decode_v6) for every covered call; VP_DEC_ATTN=auto picks per
# call from the SM count of the CURRENT stream (the capture stream while a decode CUDA graph is being captured, so a
# graph replays the kernel chosen for its own partition): <= VP_DEC_ATTN_V6_MAX_SM (default 64) -> v6, else v3.
# The SM count comes from VP_STREAM_SMS (streams made by create_greenctx_stream_by_value), else pdmux_context
# STREAM_GROUPS / SM_COUNTS, else the whole device.
_DA_MODE = os.environ.get("VP_DEC_ATTN", "")
if _DA_MODE in ("v3", "v6", "auto"):
    import importlib.abc
    import importlib.machinery
    import threading

    _da_state = threading.local()
    _da_count = {"v3": 0, "v6": 0, "fa3": 0}
    _da_seen = set()
    _da_v6_max = int(os.environ.get("VP_DEC_ATTN_V6_MAX_SM", "64"))

    def _da_stream_sms():
        import torch
        ptr = int(torch.cuda.current_stream().cuda_stream)
        n = VP_STREAM_SMS.get(ptr)
        if n is None:
            try:
                import sglang.srt.multiplex.pdmux_context as pc
                for gi, grp in enumerate(pc.STREAM_GROUPS or []):
                    for j, st in enumerate(grp):
                        if st is not None and int(st.cuda_stream) == ptr and pc.SM_COUNTS:
                            # groups 0 and -1 are ordinary streams, listed as (total, 0) / (0, total): whole GPU
                            n = int(pc.SM_COUNTS[gi][j]) or None
                            if n is not None: VP_STREAM_SMS[ptr] = n
            except Exception:
                pass
        if n is None:
            n = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
        return ptr, n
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
                    kern = _DA_MODE
                    if kern == "auto":
                        ptr, nsm = _da_stream_sms()
                        kern = "v6" if nsm <= _da_v6_max else "v3"
                        if _da_log and (ptr, kern) not in _da_seen:
                            import torch
                            _da_seen.add((ptr, kern))
                            print(f"[vp_dec_attn] auto: stream {ptr:#x} {nsm} SM -> {kern} "
                                  f"(capturing={torch.cuda.is_current_stream_capturing()})", file=sys.stderr, flush=True)
                    chk = _vda.supported_v6 if kern == "v6" else _vda.supported
                    reason = chk(kw["q"], kw["k_cache"], kw["v_cache"], kw.get("page_table"), kw.get("cache_seqlens"))
                if reason is None:
                    _da_count[kern] += 1
                    if _da_log and _da_count[kern] in (1, 1000, 100000):
                        print(f"[vp_dec_attn] calls v3 {_da_count['v3']} v6 {_da_count['v6']} fa3 fallbacks {_da_count['fa3']}", file=sys.stderr, flush=True)
                    fn = _vda.decode_v6 if kern == "v6" else _vda.decode
                    return fn(kw["q"], kw["k_cache"], kw["v_cache"], kw["page_table"], kw["cache_seqlens"],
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
        print(f"[vp_dec_attn] installed mode {_DA_MODE} v6 max SM {_da_v6_max} v6 cfg {_vda.V6_CFG} flags {_vda.V6_FLAGS} (BLOCK_N {_vda.BLOCK_N}, warps {_vda.NUM_WARPS}, stages {_vda.NUM_STAGES}, min bs {_da_min_bs})", file=sys.stderr, flush=True)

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


# ------------------------------------------------------------------------------------------------------------------
# pyhook10 addition (MEASURE X3 cont. 8 B): DeepGEMM num_sms override by exact (N, K, M).
#   VP_DG_SMS_TABLE=1 uses the measured Qwen3-30B-A3B table: o_proj (N 2048, K 4096) M 1536 -> 128, M 2048 -> 104;
#     qkv_proj (N 5120, K 2048) M 2048 -> 112 (bitwise identical to the default, job 850481).
#     Any other value is an explicit list "N,K,M=SMS;N,K,M=SMS;...".
#     Applied only while deep_gemm.get_num_sms() is the whole device (a partition-aware num_sms set by someone else
#     is left alone), at eager call time or at CUDA-graph capture time (the graph keeps the launch it captured).
#   VP_DG_MLOG=<path>: JSON with the token count of every model forward (= the M of o_proj / qkv_proj) by forward
#     mode, plus DeepGEMM fp8 call counts per (N, K, M) and table hits (graph replays do not reach Python: their M is
#     counted at the forward level, the DeepGEMM per-call counts cover eager calls and captures only). Rewritten every
#     200 forwards and at exit.
_DG_TAB_ENV = os.environ.get("VP_DG_SMS_TABLE", "")
_DG_MLOG = os.environ.get("VP_DG_MLOG", "")
if _DG_TAB_ENV or _DG_MLOG:
    import importlib.abc
    import importlib.machinery
    import json as _dg_json
    import atexit as _dg_atexit

    if _DG_TAB_ENV in ("", "0"):
        _DG_TAB = {}
    elif _DG_TAB_ENV == "1":
        _DG_TAB = {(2048, 4096, 1536): 128, (2048, 4096, 2048): 104, (5120, 2048, 2048): 112}
    else:
        _DG_TAB = {}
        for it in _DG_TAB_ENV.split(";"):
            if it.strip():
                key, val = it.split("=")
                _DG_TAB[tuple(int(x) for x in key.split(","))] = int(val)
    _DG_ST = {"fwd": {}, "calls": {}, "hits": {}, "n_fwd": 0}

    def _dg_dump():
        if not _DG_MLOG:
            return
        try:
            out = {"table": {f"{k[0]},{k[1]},{k[2]}": v for k, v in _DG_TAB.items()},
                   "forward_tokens": {m: {str(t): c for t, c in sorted(h.items())} for m, h in _DG_ST["fwd"].items()},
                   "dg_calls": {f"{k[0]},{k[1]},{k[2]}": c for k, c in sorted(_DG_ST["calls"].items())},
                   "dg_table_hits": {f"{k[0]},{k[1]},{k[2]}": c for k, c in sorted(_DG_ST["hits"].items())},
                   "n_forward": _DG_ST["n_fwd"], "pid": os.getpid()}
            tmp = f"{_DG_MLOG}.{os.getpid()}.tmp"
            with open(tmp, "w") as f:
                _dg_json.dump(out, f)
            os.replace(tmp, f"{_DG_MLOG}.{os.getpid()}.json")
        except Exception as e:
            print(f"[vp_dg] dump failed: {e!r}", file=sys.stderr, flush=True)

    def _dg_patch_entry(mod):
        dg = mod.deep_gemm
        orig = dg.fp8_gemm_nt
        dev_sms = [None]

        def fp8_gemm_nt(lhs, rhs, out, *a, **kw):
            try:
                m, k = lhs[0].shape[0], lhs[0].shape[1]; n = rhs[0].shape[0]
            except Exception:
                return orig(lhs, rhs, out, *a, **kw)
            key = (int(n), int(k), int(m))
            _DG_ST["calls"][key] = _DG_ST["calls"].get(key, 0) + 1
            t = _DG_TAB.get(key)
            if t is not None:
                if dev_sms[0] is None:
                    import torch
                    dev_sms[0] = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
                cur = dg.get_num_sms()
                if cur == dev_sms[0]:
                    _DG_ST["hits"][key] = _DG_ST["hits"].get(key, 0) + 1
                    dg.set_num_sms(t)
                    try:
                        return orig(lhs, rhs, out, *a, **kw)
                    finally:
                        dg.set_num_sms(cur)
            return orig(lhs, rhs, out, *a, **kw)

        dg.fp8_gemm_nt = fp8_gemm_nt
        print(f"[vp_dg] deep_gemm.fp8_gemm_nt wrapped: table {_DG_TAB} mlog {_DG_MLOG or '-'}", file=sys.stderr, flush=True)

    def _dg_patch_runner(mod):
        cls = mod.ModelRunner

        def wrap(name):
            f0 = getattr(cls, name)

            def f(self, forward_batch, *a, **kw):
                try:
                    t = int(forward_batch.input_ids.shape[0])
                    md = forward_batch.forward_mode.name + ("_split" if name == "forward_split_prefill" else "")
                    h = _DG_ST["fwd"].setdefault(md, {}); h[t] = h.get(t, 0) + 1
                    _DG_ST["n_fwd"] += 1
                    if _DG_ST["n_fwd"] % 200 == 0:
                        _dg_dump()
                except Exception:
                    pass
                return f0(self, forward_batch, *a, **kw)
            setattr(cls, name, f)

        for nm in ("forward", "forward_split_prefill"):
            if hasattr(cls, nm):
                wrap(nm)
        _dg_atexit.register(_dg_dump)
        print("[vp_dg] ModelRunner.forward token-count log installed", file=sys.stderr, flush=True)

    _DG_TARGETS = {"sglang.srt.layers.deep_gemm_wrapper.entrypoint": _dg_patch_entry}
    if _DG_MLOG:
        _DG_TARGETS["sglang.srt.model_executor.model_runner"] = _dg_patch_runner

    class _DgLoader(importlib.abc.Loader):
        def __init__(self, inner, fn):
            self.inner, self.fn = inner, fn

        def create_module(self, spec):
            return self.inner.create_module(spec)

        def exec_module(self, module):
            self.inner.exec_module(module)
            try:
                self.fn(module)
            except Exception as e:
                print(f"[vp_dg] patch of {module.__name__} failed: {e!r}", file=sys.stderr, flush=True)

    class _DgFinder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            fn = _DG_TARGETS.get(name)
            if fn is None:
                return None
            spec = importlib.machinery.PathFinder.find_spec(name, path)
            if spec is not None and spec.loader is not None:
                spec.loader = _DgLoader(spec.loader, fn)
            return spec

    sys.meta_path.insert(0, _DgFinder())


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


# ---- pyhook23: VP_SWITCH_US=<us> -> sys.setswitchinterval (CPython GIL hand-off interval, default 5000 us). A thread
# that wants the GIL waits up to one interval before the holder is asked to drop it; a shorter interval shortens the
# prefill worker's waits behind the decode loop (and vice versa) at the cost of more switches.
if os.environ.get("VP_SWITCH_US"):
    sys.setswitchinterval(float(os.environ["VP_SWITCH_US"]) / 1e6)
    print(f"[vp_gil] sys.setswitchinterval({float(os.environ['VP_SWITCH_US']) / 1e6})", file=sys.stderr, flush=True)


# ---- pyhook28: speculative (EAGLE/EAGLE3) draft model under pdmux. The draft ModelRunner inherits enable_pdmux from
# the server args, so its eager runner looks up a per-stream-group decode attention backend while the draft CUDA
# graph runners (eagle_draft_cuda_graph_runner.py:141 sets enable_pdmux = False) initialise metadata on the draft's
# plain attn_backend -> forward_metadata is None during draft graph capture. Make the draft runner non-pdmux
# throughout: plain attention backends (no group) and enable_pdmux = False on every runner built for it.
if os.environ.get("VP_PDMUX_OVERLAP") == "1":
    import importlib.abc as _ia28, importlib.machinery as _im28

    def _p28_setup(mod):
        orig = mod.build_attention_backends

        def build_attention_backends(*a, **k):
            res = orig(*a, **k)
            mr = k.get("model_runner", a[0] if a else None)
            if getattr(mr, "is_draft_worker", False) and res.decode_attn_backend_group:
                res = mod.AttentionBackends(attn_backend=res.attn_backend, decode_attn_backend=None,
                                            decode_attn_backend_group=[],
                                            prefill_attention_backend_str=res.prefill_attention_backend_str,
                                            decode_attention_backend_str=res.decode_attention_backend_str)
                print("[vp_spec] draft model runner: plain attention backends (no pdmux group)", file=sys.stderr, flush=True)
            return res
        mod.build_attention_backends = build_attention_backends

    def _p28_base(mod):
        cls = mod.BaseRunner
        oi = cls.__init__

        def __init__(self, model_runner, *a, **k):
            oi(self, model_runner, *a, **k)
            if getattr(model_runner, "is_draft_worker", False):
                self.enable_pdmux = False
        cls.__init__ = __init__

    _P28 = {"sglang.srt.model_executor.model_runner_components.attention_backend_setup": _p28_setup,
            "sglang.srt.model_executor.runner.base_runner": _p28_base}

    class _P28Loader(_ia28.Loader):
        def __init__(self, inner, fn): self.inner, self.fn = inner, fn
        def create_module(self, spec): return self.inner.create_module(spec)
        def exec_module(self, module):
            self.inner.exec_module(module); self.fn(module)

    class _P28Finder(_ia28.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            fn = _P28.get(name)
            if fn is None:
                return None
            spec = _im28.PathFinder.find_spec(name, path)
            if spec is not None and spec.loader is not None:
                spec.loader = _P28Loader(spec.loader, fn)
            return spec

    sys.meta_path.insert(0, _P28Finder())


# ---- pyhook30: VP_SPEC_TRACE=1 -- trace the per-request KV / spec state when a new request first joins a NON-EMPTY
# decode batch under speculative decoding (same hooks fire on the native colocate path and on our PD merge):
#   ScheduleBatch.merge_batch(self, other): state of the incoming requests (and two existing ones) before the merge
#   eagle_utils.eagle_prepare_for_decode(batch): state of those requests right after their first spec decode prep
# Printed fields: prompt/output len, kv_committed_len, kv_allocated_len, req_pool_idx, seq_lens(_cpu) entry,
# req_to_token row around kv_allocated_len, spec_info (type, future_indices, bonus/topk), out_cache_loc range.
if os.environ.get("VP_SPEC_TRACE") == "1":
    import importlib.abc as _ia30, importlib.machinery as _im30
    _T30 = {"n": 0, "pend": {}}

    def _pidx(b, i):
        try:
            return int(b.req_pool_indices_cpu[i]) if getattr(b, "req_pool_indices_cpu", None) is not None else int(b.req_pool_indices[i])
        except Exception:
            return -1

    def _row(req, b, i=0):
        try:
            import torch
            a = int(req.kv.kv_allocated_len)
            r = b.req_to_token_pool.req_to_token[_pidx(b, i), max(0, a - 4): a + 4].tolist()
            return r
        except Exception as e:
            return repr(e)[:60]

    def _st(req, b, i, tag):
        try:
            sl = int(b.seq_lens_cpu[i]) if getattr(b, "seq_lens_cpu", None) is not None else None
        except Exception:
            sl = "?"
        return (f"[vp_trace] {tag} rid={str(req.rid)[:8]} in={len(req.origin_input_ids)} out={len(req.output_ids)} "
                f"kv_committed={req.kv.kv_committed_len} kv_alloc={req.kv.kv_allocated_len} pool_idx={_pidx(b, i)} "
                f"seq_lens_cpu={sl} row[alloc-4:alloc+4]={_row(req, b, i)}")

    def _p30_sb(mod):
        cls = mod.ScheduleBatch
        om = cls.merge_batch

        def merge_batch(self, other):
            try:
                _trace_merge(self, other)
            except Exception as _e:
                print(f"[vp_trace] merge trace failed: {_e!r}", file=sys.stderr, flush=True)
            return om(self, other)

        def _trace_merge(self, other):
            if (not self.spec_algorithm.is_none()) and self.reqs and other.reqs and _T30["n"] < 4:
                _T30["n"] += 1
                import torch
                torch.cuda.synchronize()
                si = other.spec_info
                print(f"[vp_trace] MERGE#{_T30['n']} into bs={len(self.reqs)} new={len(other.reqs)} other.spec_info={type(si).__name__} "
                      f"future_idx={getattr(si, 'future_indices', None).tolist() if getattr(si, 'future_indices', None) is not None else None} "
                      f"self.future_idx_head={getattr(self.spec_info, 'future_indices', None)[:2].tolist() if getattr(self.spec_info, 'future_indices', None) is not None else None} "
                      f"other.fwd_mode={other.forward_mode} self.fwd_mode={self.forward_mode}", file=sys.stderr, flush=True)
                for i, r in enumerate(other.reqs[:3]):
                    print(_st(r, other, i, "new "), file=sys.stderr, flush=True)
                    _T30["pend"][r.rid] = _T30["n"]
                for i, r in enumerate(self.reqs[:2]):
                    print(_st(r, self, i, "old "), file=sys.stderr, flush=True)
        cls.merge_batch = merge_batch

    def _p30_eu(mod):
        of = mod.eagle_prepare_for_decode

        def eagle_prepare_for_decode(batch):
            res = of(batch)
            try:
                _trace_prep(batch)
            except Exception as _e:
                print(f"[vp_trace] prep trace failed: {_e!r}", file=sys.stderr, flush=True)
            return res

        def _trace_prep(batch):
            if _T30["pend"]:
                hit = [(i, r) for i, r in enumerate(batch.reqs) if r.rid in _T30["pend"]]
                if hit:
                    import torch
                    torch.cuda.synchronize()
                    oc = getattr(batch, "out_cache_loc", None)
                    print(f"[vp_trace] PREP after merge: bs={len(batch.reqs)} out_cache_loc numel={None if oc is None else oc.numel()} "
                          f"min={None if oc is None or oc.numel() == 0 else int(oc.min())} max={None if oc is None or oc.numel() == 0 else int(oc.max())} "
                          f"kv pool size={batch.token_to_kv_pool_allocator.size if hasattr(batch.token_to_kv_pool_allocator, 'size') else '?'}", file=sys.stderr, flush=True)
                    for i, r in hit[:3]:
                        print(_st(r, batch, i, "prep"), file=sys.stderr, flush=True)
                        _T30["pend"].pop(r.rid, None)
        mod.eagle_prepare_for_decode = eagle_prepare_for_decode

    _P30 = {"sglang.srt.managers.schedule_batch": _p30_sb, "sglang.srt.speculative.eagle_utils": _p30_eu}

    class _P30Loader(_ia30.Loader):
        def __init__(self, inner, fn): self.inner, self.fn = inner, fn
        def create_module(self, spec): return self.inner.create_module(spec)
        def exec_module(self, module):
            self.inner.exec_module(module); self.fn(module)

    class _P30Finder(_ia30.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            fn = _P30.get(name)
            if fn is None:
                return None
            spec = _im30.PathFinder.find_spec(name, path)
            if spec is not None and spec.loader is not None:
                spec.loader = _P30Loader(spec.loader, fn)
            return spec

    sys.meta_path.insert(0, _P30Finder())
