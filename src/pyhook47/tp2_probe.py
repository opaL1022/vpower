"""pyhook46 tp2_probe (v7: + post-hang stream/event state query; v6: VP_TP2_PROBE_MODE) -- measurement and safety checks for TP2 (pd/MULTIGPU_P2_DESIGN.md 1.5 and 3.2). Changes no scheduling
decision. Active in every arm that loads pyhook46 (mixed and pdgo); with tp_size == 1 only the step log and the cost report run.

  group usage   every GroupCoordinator collective called from Python (eager calls and CUDA-graph captures) is counted by
                (thread kind, thread P flag, group, op, backend, size bucket, capturing). A combination where the P flag and the
                group disagree is a CROSS (gate 2 fails). New combinations are printed once; the table every VP_TP2_REPORT_S.
  flag check    parallel_state._ENABLE_PDMUX_P_TP must stay False (the old global flag is never written by pyhook46).
  step log      DecodeCudaGraphRunner.execute is timed with CUDA events on its stream: one CSV row per decode step
                (idx, bs, gpu_ms, cpu_t, prefill-in-flight) -> <VP_TP2_LOG>.r<rank>.steps.csv. Ranks align by idx.
  D probe       every VP_TP2_PROBE_EVERY decode steps (same idx on both ranks) an eager all-reduce of bs x hidden bf16 on the
                real decode TP group, right after the decode launch on the decode stream, timed with CUDA events; row kind
                "probe" with the prefill-in-flight flag (serving-time D all-reduce increment, coordinator 12-06).
  rank check    Scheduler.run_batch: scheduler-thread batches feed a rolling crc32 of (forward mode, rids, output lengths, last
                token); every VP_TP2_CHECK_EVERY scheduler-thread batches the ranks compare it (gloo MIN/MAX); a mismatch prints
                both values and, with VP_TP2_CHECK_EXIT=1, exits the process. Prefill-worker batches are logged (kind "pf")
                for the offline comparison. The check's own time is reported separately from the agreement cost.
  watchdog      pending work (waiting / running requests or a prefill in flight) and no scheduler-thread batch for
                VP_TP2_HANG_S s -> all thread stacks dumped; VP_TP2_HANG_EXIT=1 exits.
  cost report   tp2_route's per-iteration agreement cost (tick / agree / agree_min): per window, iterations, calls/iter,
                us/iter p50/p90/mean, iteration wall mean, agreement us per decode step and its share of the mean decode step
                interval -> stderr and <VP_TP2_LOG>.r<rank>.agree.jsonl.
"""
import collections
import faulthandler
import itertools
import json
import os
import sys
import threading
import time
import zlib

import tp2_route as _t2

PFX = os.environ.get("VP_TP2_LOG", "")
REPORT_S = float(os.environ.get("VP_TP2_REPORT_S", "30"))
PROBE_EVERY = int(os.environ.get("VP_TP2_PROBE_EVERY", "200"))
CHECK_EVERY = int(os.environ.get("VP_TP2_CHECK_EVERY", "100"))
HANG_S = float(os.environ.get("VP_TP2_HANG_S", "60"))
# v6 (P2 section 29): VP_TP2_PROBE_MODE
#   on   (default) = v5: fresh CUDA events per decode step (step log + D probe) -- creates events on the decode hot path;
#   pool = same measurements, events taken from a pool created once at the first decode step and returned after drain
#          (no cuEventCreate on the hot path; pool misses are counted and logged);
#   off  = no CUDA-touching probe at all: decode step log / D probe, collective counting (is_current_stream_capturing),
#          torch.distributed / shared-resource counters are not installed. Kept: rank check (gloo, CPU), sidx log and the
#          watchdog + hang diagnostics (CPU only).
MODE = os.environ.get("VP_TP2_PROBE_MODE", "on")
POOL_N = 512
G41 = {}            # pyhook46/sitecustomize.py puts the generated pyhook41 globals here (_VP_INFLIGHT)
S = {"use": collections.Counter(), "cross": 0, "flag_bad": 0, "sched": None, "last_batch_t": time.time(),
     "dec_idx": 0, "q": collections.deque(), "steps_f": None, "pf_f": None, "lock": threading.Lock(),
     "crc": 0, "nb": 0, "checks": 0, "mism": 0, "check_us": 0.0, "probe_buf": None, "dec_t": [], "started": False,
     "agree_f": None, "crc_t": 0, "ring": collections.deque(maxlen=2 * CHECK_EVERY),
     "pf_ring": collections.deque(maxlen=2 * CHECK_EVERY), "comm_owner": {}, "comm_patched": set(),
     "cpu_use": collections.Counter(), "cpu_cross": 0, "dcpu_n": 0, "shared": collections.Counter(),
     "pool": None, "pool_miss": 0}


def _bucket(nb):
    for lim, lab in ((256 << 10, "<=256KB"), (1 << 20, "<=1MB"), (8 << 20, "<=8MB"), (32 << 20, "<=32MB")):
        if nb <= lim:
            return lab
    return ">32MB"


def _log(msg):
    print(f"[vp_tp2p r{_t2.ST['rank']}] {msg}", file=sys.stderr, flush=True)


def _tkind():
    t = threading.current_thread()
    if t is threading.main_thread():
        return "main"
    return "worker" if "worker" in t.name else t.name


def _inflight():
    v = G41.get("_VP_INFLIGHT")
    return int(v[0]) if v else 0


def _open(sfx, header):
    if not PFX:
        return None
    f = open(f"{PFX}.r{_t2.ST['rank']}.{sfx}", "w", buffering=1)   # line-buffered: rows survive os._exit (v2)
    f.write(header)
    return f


# ---------------------------------------------------------------- group usage
def patch_group_coordinator(ps):
    if MODE == "off":
        _log("probe mode off: GroupCoordinator collectives not counted"); return
    GC = ps.GroupCoordinator
    import torch

    def rec(self, op, method, nbytes):
        try:
            P = _t2.ST.get("P"); p = _t2.is_p()
            cap = torch.cuda.is_current_stream_capturing()
            b = _bucket(nbytes)
            key = (_tkind(), p, self.unique_name, op, method, b, cap)
            S["use"][key] += 1
            if S["use"][key] == 1:
                _log(f"group use: thread {key[0]} P-flag {p} group {key[2]} op {op} backend {method} size {b} capturing {cap}")
            if P is not None and (p != (self is P)):
                S["cross"] += 1
                if S["cross"] <= 5:
                    _log(f"CROSS: thread {key[0]} P-flag {p} used group {self.unique_name} ({op})")
        except Exception as e:
            _log(f"rec failed {e!r}")

    def wrap(name, op, size_arg=0, method_arg=None):
        o = getattr(GC, name, None)
        if o is None:
            return

        def w(self, *a, _o=o, **k):
            try:
                x = a[size_arg] if len(a) > size_arg else None
                nb = int(x.numel() * x.element_size()) if hasattr(x, "numel") else 0
                m = a[method_arg] if (method_arg is not None and len(a) > method_arg) else name
            except Exception:
                nb, m = 0, name
            rec(self, op, str(m), nb)
            return _o(self, *a, **k)
        setattr(GC, name, w)
    wrap("_all_reduce_out_place", "all_reduce", 0, 1)
    wrap("_all_reduce_in_place", "all_reduce", 0)
    wrap("all_gather", "all_gather", 0)
    wrap("all_gather_into_tensor", "all_gather", 1)
    wrap("reduce_scatter_tensor", "reduce_scatter", 1)
    wrap("broadcast", "broadcast", 0)

    # v2: communicator-level coverage. The GroupCoordinator wrappers above saw no decode-graph capture at all in 976964
    # (mixed too), so the collectives are also counted where they hit the device: the CA / pynccl communicator objects,
    # whatever Python path led there. Each communicator object is mapped to its owning group; a call from a thread whose
    # P flag disagrees with the owner (owner is the prefill group <=> P flag) is a CROSS.
    gi = GC.__init__

    def init(self, *a, **k):
        gi(self, *a, **k)
        try:
            for attr, meths in (("ca_comm", ("custom_all_reduce",)), ("pynccl_comm", ("all_reduce", "outplace_all_reduce"))):
                c = getattr(self, attr, None)
                if c is None:
                    continue
                S["comm_owner"][id(c)] = self.unique_name
                _log(f"comm owner: {attr} {type(c).__name__} id {id(c):#x} -> group {self.unique_name}")
                cls = type(c)
                for m in meths:
                    o = getattr(cls, m, None)
                    if o is None or (cls, m) in S["comm_patched"]:
                        continue
                    S["comm_patched"].add((cls, m))

                    def w(cobj, *aa, _o=o, _attr=attr, _m=m, **kk):
                        try:
                            x = aa[0] if aa else None
                            nb = int(x.numel() * x.element_size()) if hasattr(x, "numel") else 0
                            rec_comm(cobj, f"{_attr}.{_m}", nb)
                        except Exception as e:
                            _log(f"rec_comm failed {e!r}")
                        return _o(cobj, *aa, **kk)
                    setattr(cls, m, w)
        except Exception as e:
            _log(f"comm patch failed {e!r}")
    GC.__init__ = init

    def rec_comm(cobj, what, nbytes):
        owner = S["comm_owner"].get(id(cobj), "?")
        P = _t2.ST.get("P"); p = _t2.is_p()
        cap = torch.cuda.is_current_stream_capturing()
        key = (_tkind(), p, owner, "dev", what, _bucket(nbytes), cap)
        S["use"][key] += 1
        if S["use"][key] == 1:
            _log(f"group use: thread {key[0]} P-flag {p} group {owner} op dev backend {what} size {key[5]} capturing {cap}")
        if P is not None and owner != "?" and (p != (owner == P.unique_name)):
            S["cross"] += 1
            if S["cross"] <= 5:
                _log(f"CROSS: thread {key[0]} P-flag {p} used communicator of group {owner} ({what})")
    _log("GroupCoordinator collectives counted by (thread, P flag, group); CA / pynccl communicators counted at device level")


# ---------------------------------------------------------------- decode step log + D probe
def _drain(force=False):
    q = S["q"]
    while q and (force or q[0][3].query()):
        idx, bs, e0, e1, tc, inf, kind = q.popleft()
        if force:
            e1.synchronize()
        if S["steps_f"] is not None:
            S["steps_f"].write(f"{kind},{idx},{bs},{e0.elapsed_time(e1):.4f},{tc:.6f},{inf}\n")
        if MODE == "pool":
            S["pool"].append(e0); S["pool"].append(e1)


def _ev():
    """v6: a timing event; in pool mode taken from the pre-created pool (fresh one only on a miss, counted)."""
    import torch
    if MODE == "pool":
        if S["pool"]:
            return S["pool"].pop()
        S["pool_miss"] += 1
        if S["pool_miss"] in (1, 10, 100, 1000):
            _log(f"event pool miss #{S['pool_miss']} (pool {POOL_N}, queue {len(S['q'])})")
    return torch.cuda.Event(enable_timing=True)


def patch_decode_runner(mod):
    import torch
    if MODE == "off":
        _log("probe mode off: decode step log / D probe not installed"); return
    o = mod.DecodeCudaGraphRunner.execute
    hid = {"h": None}

    def execute(self, forward_batch, *a, **k):
        if S["steps_f"] is None and PFX:
            S["steps_f"] = _open("steps.csv", "kind,idx,bs,gpu_ms,cpu_t,pf_inflight\n")
        bs = int(getattr(forward_batch, "batch_size", 0) or 0)
        if MODE == "pool" and S["pool"] is None:
            S["pool"] = []
            for _ in range(POOL_N):   # created once here (first decode step, warm-up), never on the hot path afterwards
                _e = torch.cuda.Event(enable_timing=True); _e.record(); S["pool"].append(_e)
            torch.cuda.current_stream().synchronize()
            _log(f"event pool: {POOL_N} timing events pre-created")
        e0 = _ev(); e0.record()
        out = o(self, forward_batch, *a, **k)
        e1 = _ev(); e1.record()
        idx = S["dec_idx"]; S["dec_idx"] += 1
        tc = time.perf_counter(); inf = _inflight()
        S["q"].append((idx, bs, e0, e1, tc, inf, "dec"))
        S["dec_t"].append(tc)
        if PROBE_EVERY > 0 and idx % PROBE_EVERY == PROBE_EVERY - 1 and _t2.ST["tp"] > 1 and bs > 0:
            try:
                ps = _t2.ST["ps"]
                D = _t2.ST["D"] if _t2.ST["D"] is not None else ps._TP
                if hid["h"] is None:
                    hid["h"] = int(self.model_runner.model_config.hidden_size)
                    S["probe_buf"] = torch.ones(512 * hid["h"], dtype=torch.bfloat16, device=torch.cuda.current_device())
                x = S["probe_buf"][: bs * hid["h"]]
                p0 = _ev(); p0.record()
                prev = _t2.set_p(False)
                try:
                    D.all_reduce(x)
                finally:
                    _t2.set_p(prev)
                p1 = _ev(); p1.record()
                S["q"].append((idx, bs, p0, p1, tc, inf, "probe"))
            except Exception as e:
                _log(f"probe failed {e!r}")
        _drain()
        return out
    mod.DecodeCudaGraphRunner.execute = execute
    _log(f"DecodeCudaGraphRunner.execute (probe mode {MODE}): step log{' + D probe every %d steps' % PROBE_EVERY if PROBE_EVERY else ''}")


# ---------------------------------------------------------------- rank check + heartbeat
def patch_scheduler(mod):
    import torch
    import torch.distributed as dist
    # v6: the value the rank process actually sees (SGLang's launcher hard-sets it before spawn), and whether CUDA is
    # already initialised at this point (the driver reads it at cuInit).
    _log(f"probe mode {MODE}; CUDA_DEVICE_MAX_CONNECTIONS={os.environ.get('CUDA_DEVICE_MAX_CONNECTIONS')} "
         f"(cuda initialised: {torch.cuda.is_initialized()})")
    cls = mod.Scheduler
    o = cls.run_batch

    def run_batch(self, batch, *a, **k):
        if S["sched"] is None:
            S["sched"] = self
            _start_watchdog()
        # v2: two streams -- membership (forward mode + rid order) and tokens (output length + last token) -- so a mismatch
        # says which diverged first; plus a ring of the last 2*CHECK_EVERY batches (rids, lengths, last tokens, extend
        # lengths, waiting-queue head, free KV, prefill in flight, agreement counters) dumped on mismatch.
        try:
            reqs = getattr(batch, "reqs", None) or []
            fm = str(getattr(batch, "forward_mode", ""))
            rids = [str(r.rid) for r in reqs]
            lens = [len(r.output_ids) for r in reqs]
            last = [int(r.output_ids[-1]) if r.output_ids else -1 for r in reqs]
            cm = zlib.crc32(f"{fm}#{'|'.join(rids)}".encode())
            ct = zlib.crc32(f"{lens}#{last}".encode())
            c = zlib.crc32(f"{cm}:{ct}".encode())
        except Exception as e:
            reqs, fm, rids, lens, last, cm, ct, c = [], "", [], [], [], 0, 0, 0; _log(f"crc failed {e!r}")
        kind = _tkind()
        try:
            ext = [int(getattr(r, "extend_input_len", 0) or 0) for r in reqs]
            wq = [str(r.rid) for r in itertools.islice(getattr(self, "waiting_queue", None) or [], 16)]
            alloc = getattr(self, "token_to_kv_pool_allocator", None)
            kv = int(alloc.available_size()) if alloc is not None else -1
        except Exception:
            ext, wq, kv = [], [], -1
        row = {"nb": S["nb"] + (1 if kind == "main" else 0), "t": time.perf_counter(), "thread": kind, "fm": fm,
               "rids": rids, "lens": lens, "last": last, "ext": ext, "cm": cm, "ct": ct, "wq": wq, "kv": kv,
               "inflight": _inflight(), "iters": _t2.ST.get("iters"), "calls": _t2.ST.get("calls"), "dec_idx": S["dec_idx"],
               "dcpu_n": S["dcpu_n"]}
        if kind == "main":
            S["ring"].append(row)
            S["last_batch_t"] = time.time()
            S["crc"] = zlib.crc32(f"{S['crc']}:{cm}".encode())
            S["crc_t"] = zlib.crc32(f"{S['crc_t']}:{ct}".encode()); S["nb"] += 1
            if _t2.ST["tp"] > 1 and _t2.ST["cpu"] is not None and S["nb"] % CHECK_EVERY == 0:
                t0 = time.perf_counter()
                a_, b_ = float(S["crc"]), float(S["crc_t"])
                x = torch.tensor([a_, -a_, b_, -b_], dtype=torch.float64)
                dist.all_reduce(x, op=dist.ReduceOp.MIN, group=_t2.ST["cpu"])
                S["checks"] += 1
                bad_m = x[0].item() != -x[1].item(); bad_t = x[2].item() != -x[3].item()
                if bad_m or bad_t:
                    S["mism"] += 1
                    _log(f"RANK MISMATCH at scheduler batch {S['nb']}: membership {'DIFF' if bad_m else 'same'} "
                         f"(min {x[0].item():.0f} max {-x[1].item():.0f}), tokens {'DIFF' if bad_t else 'same'} "
                         f"(min {x[2].item():.0f} max {-x[3].item():.0f})")
                    _dump_ring(S["nb"], bad_m, bad_t)
                    if os.environ.get("VP_TP2_CHECK_EXIT") == "1":
                        faulthandler.dump_traceback(all_threads=True); os._exit(9)
                S["check_us"] += (time.perf_counter() - t0) * 1e6
        else:
            with S["lock"]:
                if S["pf_f"] is None and PFX:
                    S["pf_f"] = _open("pf.csv", "kind,thread,bs,crc,t\n")
                S["pf_ring"].append(row)
                if S["pf_f"] is not None:
                    S["pf_f"].write(f"pf,{_tkind()},{len(getattr(batch, 'reqs', []) or [])},{c},{time.perf_counter():.6f}\n")
        return o(self, batch, *a, **k)
    cls.run_batch = run_batch
    _log(f"Scheduler.run_batch: rank check every {CHECK_EVERY} scheduler batches, heartbeat")
    # v4: every stream-group choice (green-ctx layouts pick the SM partition here) -> <arm>.r<k>.sidx.csv, compared across
    # ranks offline (its inputs -- running batch, split_prefill_batch -- are meant to be rank-consistent already).
    oa = getattr(cls, "adjust_stream_groups", None)
    if oa is not None:
        def adjust_stream_groups(self, *a, **k):
            r = oa(self, *a, **k)
            try:
                rb = k.get("running_batch", a[0] if a else None)
                bs = 0 if rb is None or rb.is_empty() else rb.batch_size()
                with S["lock"]:
                    if S.get("sidx_f") is None and PFX:
                        S["sidx_f"] = _open("sidx.csv", "n,thread,sidx,bs,split\n")
                    S["sidx_n"] = S.get("sidx_n", 0) + 1
                    if S.get("sidx_f") is not None:
                        S["sidx_f"].write(f"{S['sidx_n']},{_tkind()},{r[0]},{bs},{1 if self.split_prefill_batch else 0}\n")
            except Exception as e:
                _log(f"sidx log failed {e!r}")
            return r
        cls.adjust_stream_groups = adjust_stream_groups
        _log("Scheduler.adjust_stream_groups: logged per call (sidx.csv)")


# ---------------------------------------------------------------- CPU (gloo) group usage (v2)
# The agreement, the rank check and SGLang's own request broadcast all use the decode group's cpu_group from the main thread;
# gloo pairs operations by order, so a call from another thread on that group (or unequal call counts) would silently pair
# the wrong payloads. Every torch.distributed collective on a known cpu_group is counted by (thread, group); a non-main
# thread on the decode cpu_group is a CPU CROSS. The per-thread call count goes into the rank-check ring.
def patch_torch_dist():
    import torch.distributed as dist
    if MODE == "off":
        return
    names = ("all_reduce", "broadcast", "all_gather", "all_gather_object", "broadcast_object_list", "barrier",
             "gather_object", "scatter_object_list", "reduce", "all_to_all")

    def gname(g):
        D, P = _t2.ST.get("D"), _t2.ST.get("P")
        if g is None:
            return None
        if D is not None and g is D.cpu_group:
            return "D.cpu"
        if P is not None and g is P.cpu_group:
            return "P.cpu"
        if D is not None and g is D.device_group:   # v3: raw torch.distributed on the NCCL groups too (sampler tp_sync_group ...)
            return "D.dev"
        if P is not None and g is P.device_group:
            return "P.dev"
        return None
    for n in names:
        o = getattr(dist, n, None)
        if o is None or getattr(o, "_vp_tp2", False):
            continue

        def w(*a, _o=o, _n=n, **k):
            try:
                g = gname(k.get("group"))
                if g is not None:
                    t = _tkind()
                    key = (t, g, _n)
                    S["cpu_use"][key] += 1
                    if S["cpu_use"][key] == 1:
                        _log(f"cpu group use: thread {t} group {g} op {_n}")
                    if g in ("D.cpu", "D.dev") and (t != "main" or _t2.is_p()):
                        S["cpu_cross"] += 1
                        if S["cpu_cross"] <= 5:
                            _log(f"CPU CROSS: thread {t} (P flag {_t2.is_p()}) called {_n} on {g}")
                    if t == "main" and g == "D.cpu":
                        S["dcpu_n"] += 1
            except Exception:
                pass
            return _o(*a, **k)
        w._vp_tp2 = True
        setattr(dist, n, w)
    _log("torch.distributed collectives on the decode / prefill cpu_group counted by thread")


# ---------------------------------------------------------------- process-global comm resources (v3, design 13)
def patch_fi_fusion(mod):
    """FlashInfer AR fusion: every use of its process-global workspace goes through _get_workspace_manager (looked up as a
    module global at call time). The prefill thread must never reach it (with fusion disabled nobody should): a call from a
    P-flag thread is a SHARED CROSS; decode-thread calls are counted."""
    if MODE == "off":
        return
    o = getattr(mod, "_get_workspace_manager", None)
    if o is None:
        return

    def w(*a, _o=o, **k):
        key = ("fi_workspace", _tkind(), _t2.is_p())
        S["shared"][key] += 1
        if _t2.is_p() or _tkind() == "worker":
            S["cross"] += 1
            if S["cross"] <= 5:
                _log(f"SHARED CROSS: thread {_tkind()} P-flag {_t2.is_p()} reached the FlashInfer fusion workspace")
        return _o(*a, **k)
    mod._get_workspace_manager = w
    _log("FlashInfer fusion workspace entry counted (prefill-thread use is flagged)")


def patch_multimem_probe(mod):
    """Counts MultimemAllGatherer use by thread on top of tp2_route.patch_multimem (which must run first): a P-flag call that
    reaches the symmetric-buffer path (i.e. past the router's bypass) is a SHARED CROSS."""
    if MODE == "off":
        return
    st = getattr(mod, "all_gather_inner", None)
    if st is None:
        return

    def w(*a, _o=st, **k):
        key = ("multimem_inner", _tkind(), _t2.is_p())
        S["shared"][key] += 1
        if _t2.is_p() or _tkind() == "worker":
            S["cross"] += 1
            if S["cross"] <= 5:
                _log(f"SHARED CROSS: thread {_tkind()} P-flag {_t2.is_p()} reached the multimem symmetric buffer")
        return _o(*a, **k)
    mod.all_gather_inner = w
    _log("MultimemAllGatherer symmetric-buffer path counted (prefill-thread use is flagged)")


def patch_sampler(mod):
    """Sampler._sync_token_ids_across_tp uses tp_sync_group, bound to the decode group at init. Only active with
    SYNC_TOKEN_IDS_ACROSS_TP or grammars (off here); counted, prefill-thread use = CROSS (also caught as D.dev above)."""
    if MODE == "off":
        return
    cls = getattr(mod, "Sampler", None)
    o = getattr(cls, "_sync_token_ids_across_tp", None) if cls is not None else None
    if o is None:
        return

    def w(self, ids, info, _o=o):
        # v3b: count only calls that actually issue the collective (977128 counted every entry, incl. the no-op ones)
        if getattr(mod, "SYNC_TOKEN_IDS_ACROSS_TP", False) or getattr(info, "grammars", None):
            key = ("sampler_sync", _tkind(), _t2.is_p())
            S["shared"][key] += 1
        return _o(self, ids, info)
    cls._sync_token_ids_across_tp = w


def _dump_ring(nb, bad_m, bad_t):
    """Both ranks reach this at the same check (the all-reduce result is identical), so both write their ring."""
    try:
        _drain()
        for f in (S["steps_f"], S["pf_f"], S["agree_f"]):
            if f is not None:
                f.flush()
        with S["lock"]:
            pf = list(S["pf_ring"])
        if PFX:
            with open(f"{PFX}.r{_t2.ST['rank']}.mism.json", "w") as f:
                json.dump({"nb": nb, "membership_diff": bad_m, "tokens_diff": bad_t, "check_every": CHECK_EVERY,
                           "main": list(S["ring"]), "pf": pf}, f)
        _log(f"ring dumped ({len(S['ring'])} main, {len(S['pf_ring'])} prefill-worker batches)")
    except Exception as e:
        _log(f"ring dump failed {e!r}")


def _pending(sc):
    try:
        rb = sc.running_batch
        return bool(sc.waiting_queue) or (rb is not None and not rb.is_empty()) or _inflight() > 0
    except Exception:
        return False


def _report():
    h = _t2.take_hist()
    dt = S["dec_t"]; S["dec_t"] = []
    nd = len(dt)
    step = (dt[-1] - dt[0]) / (nd - 1) * 1e6 if nd > 1 else float("nan")
    rec = {"t": time.time(), "probe_mode": MODE, "pool_miss": S["pool_miss"], "iters": len(h), "dec_steps": nd, "dec_step_us_mean": step,
           "checks": S["checks"], "mismatch": S["mism"], "check_us_total": S["check_us"], "cross": S["cross"],
           "flag_bad": S["flag_bad"], "tp": _t2.ST["tp"], "cpu_cross": S["cpu_cross"]}
    if h:
        us = sorted(x[0] for x in h)
        rec.update(calls_per_iter=sum(x[1] for x in h) / len(h), agree_us_p50=us[len(us) // 2], agree_us_p90=us[int(0.9 * len(us))],
                   agree_us_mean=sum(us) / len(us), iter_wall_us_mean=sum(x[2] for x in h) / len(h),
                   agree_us_total=sum(us))
        if nd > 1:
            rec["agree_us_per_dec_step"] = rec["agree_us_total"] / nd
            rec["agree_share_of_dec_step"] = rec["agree_us_per_dec_step"] / step
    wd = _t2.take_wd()   # v4: agreement wait decomposition (gate 4)
    if wd:
        n = len(wd)
        pl = sorted(x[0] for x in wd); po = sorted(x[1] for x in wd)
        rec.update(wd_n=n, peer_late_us_total=sum(pl), post_us_total=sum(po), peer_late_us_p50=pl[n // 2], peer_late_us_p90=pl[int(0.9 * n)],
                   post_us_p50=po[n // 2], post_us_p90=po[int(0.9 * n)], last_arrival_share=sum(x[2] for x in wd) / n,
                   pre_us_mean=sum(x[3] for x in wd) / n)
    if S["agree_f"] is None and PFX:
        S["agree_f"] = _open("agree.jsonl", "")
    if S["agree_f"] is not None:
        S["agree_f"].write(json.dumps(rec) + "\n"); S["agree_f"].flush()
    if h or nd:
        _log("cost: " + " ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items() if k != "t"))
    try:
        if S["steps_f"] is not None:
            S["steps_f"].flush()
        if S["pf_f"] is not None:
            S["pf_f"].flush()
    except Exception:
        pass


def _hang_state_query(timeout_s=20.0):
    """v7 (P2 section 32): after a hang, query (non-blocking CUDA queries, in a helper thread joined with a timeout -- a query
    may itself wait on the driver lock) whether the prefill / decode / side / schedule / copy streams are idle and whether
    the fence-4 allocator event and the last decode event completed. Each result is logged as soon as it returns, so a
    query that blocks is visible as the last line before 'state query timed out'."""
    def q():
        try:
            import sglang.srt.multiplex.pdmux_context as pc
            sc = S["sched"]; dbg = _t2.ST.get("vp_dbg") or {}
            xs = dbg.get("xstate") or {}
            items = []
            for gi, (ps_, ds_) in enumerate(list(pc.STREAM_GROUPS)[:1]):
                items += [(f"group{gi}.prefill_stream", ps_), (f"group{gi}.decode_stream", ds_)]
            items += [("alloc_side", dbg.get("alloc_side")), ("schedule_stream", getattr(sc, "schedule_stream", None)),
                      ("forward_stream", getattr(sc, "forward_stream", None)), ("copy_stream", getattr(sc, "copy_stream", None)),
                      ("alloc_ev", xs.get("alloc_ev")), ("last_dec_ev", xs.get("last_dec_ev"))]
            for nm, obj in items:
                if obj is None:
                    _log(f"state: {nm} = none"); continue
                _log(f"state: querying {nm}")
                _log(f"state: {nm} idle/done = {obj.query()}")
        except Exception as e:
            _log(f"state query failed {e!r}")
    th = threading.Thread(target=q, daemon=True, name="vp_tp2_state"); th.start(); th.join(timeout_s)
    if th.is_alive():
        _log(f"state query timed out after {timeout_s:.0f} s (last 'querying' line = the call that blocked)")


def _start_watchdog():
    if S["started"]:
        return
    S["started"] = True

    def loop():
        last_rep = time.time(); dumped = False
        while True:
            time.sleep(5)
            try:
                ps = _t2.ST.get("ps")
                if ps is not None and getattr(ps, "_ENABLE_PDMUX_P_TP", False):
                    S["flag_bad"] += 1
                    _log("FLAG: parallel_state._ENABLE_PDMUX_P_TP is True (the old global flag was written)")
                sc = S["sched"]
                if sc is not None and _pending(sc) and time.time() - S["last_batch_t"] > HANG_S:
                    if not dumped:
                        _log(f"HANG: pending work and no scheduler batch for {time.time() - S['last_batch_t']:.0f} s; stacks follow")
                        faulthandler.dump_traceback(all_threads=True); dumped = True
                        dg = os.environ.get("VP_TP2_HANG_DIAG", "")   # v5: GPU-side evidence (nvidia-smi, py-spy --native, cuda-gdb kernels)
                        if dg and PFX:
                            import subprocess
                            try:
                                _log(f"HANG diag: {dg} pid {os.getpid()}")
                                subprocess.run(["bash", dg, str(os.getpid()), f"{PFX}.r{_t2.ST['rank']}.hang"], timeout=230)
                                _log("HANG diag done")
                            except Exception as e:
                                _log(f"HANG diag failed {e!r}")
                        _hang_state_query()   # v7: after the diagnostics (which only observe), query stream / event state
                        if os.environ.get("VP_TP2_HANG_EXIT") == "1":
                            os._exit(7)
                else:
                    dumped = False
                if time.time() - last_rep >= REPORT_S:
                    last_rep = time.time()
                    _report()
                    tab = sorted(S["use"].items(), key=lambda kv: -kv[1])
                    _log(f"group use table ({len(tab)} combos, cross {S['cross']}): " +
                         "; ".join(f"{k[0]}/p{int(k[1])}/{k[2]}/{k[3]}/{k[4]}/{k[5]}/cap{int(k[6])}={v}" for k, v in tab[:32]))
                    _log(f"shared resource use: multimem p_bypass={_t2.SHARED['multimem_p_bypass']} d={_t2.SHARED['multimem_d']}; " +
                         "; ".join(f"{k[0]}/{k[1]}/p{int(k[2])}={v}" for k, v in sorted(S["shared"].items())))
                    _log(f"cpu group use table (cpu cross {S['cpu_cross']}): " +
                         "; ".join(f"{k[0]}/{k[1]}/{k[2]}={v}" for k, v in sorted(S["cpu_use"].items(), key=lambda kv: -kv[1])))
            except Exception as e:
                _log(f"watchdog error {e!r}")
    threading.Thread(target=loop, daemon=True, name="vp_tp2_watchdog").start()
    _log(f"watchdog: hang {HANG_S:.0f} s, reports every {REPORT_S:.0f} s")
