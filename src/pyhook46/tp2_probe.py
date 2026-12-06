"""pyhook46 tp2_probe -- measurement and safety checks for TP2 (pd/MULTIGPU_P2_DESIGN.md 1.5 and 3.2). Changes no scheduling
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
G41 = {}            # pyhook46/sitecustomize.py puts the generated pyhook41 globals here (_VP_INFLIGHT)
S = {"use": collections.Counter(), "cross": 0, "flag_bad": 0, "sched": None, "last_batch_t": time.time(),
     "dec_idx": 0, "q": collections.deque(), "steps_f": None, "pf_f": None, "lock": threading.Lock(),
     "crc": 0, "nb": 0, "checks": 0, "mism": 0, "check_us": 0.0, "probe_buf": None, "dec_t": [], "started": False,
     "agree_f": None}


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
    f = open(f"{PFX}.r{_t2.ST['rank']}.{sfx}", "w", buffering=1 << 16)
    f.write(header)
    return f


# ---------------------------------------------------------------- group usage
def patch_group_coordinator(ps):
    GC = ps.GroupCoordinator
    import torch

    def rec(self, op, method, nbytes):
        try:
            P = _t2.ST.get("P"); p = _t2.is_p()
            cap = torch.cuda.is_current_stream_capturing()
            b = "<=1MB" if nbytes <= 1 << 20 else ("<=8MB" if nbytes <= 8 << 20 else ">8MB")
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
    _log("GroupCoordinator collectives counted by (thread, P flag, group)")


# ---------------------------------------------------------------- decode step log + D probe
def _drain(force=False):
    q = S["q"]
    while q and (force or q[0][3].query()):
        idx, bs, e0, e1, tc, inf, kind = q.popleft()
        if force:
            e1.synchronize()
        if S["steps_f"] is not None:
            S["steps_f"].write(f"{kind},{idx},{bs},{e0.elapsed_time(e1):.4f},{tc:.6f},{inf}\n")


def patch_decode_runner(mod):
    import torch
    o = mod.DecodeCudaGraphRunner.execute
    hid = {"h": None}

    def execute(self, forward_batch, *a, **k):
        if S["steps_f"] is None and PFX:
            S["steps_f"] = _open("steps.csv", "kind,idx,bs,gpu_ms,cpu_t,pf_inflight\n")
        bs = int(getattr(forward_batch, "batch_size", 0) or 0)
        e0 = torch.cuda.Event(enable_timing=True); e0.record()
        out = o(self, forward_batch, *a, **k)
        e1 = torch.cuda.Event(enable_timing=True); e1.record()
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
                p0 = torch.cuda.Event(enable_timing=True); p0.record()
                prev = _t2.set_p(False)
                try:
                    D.all_reduce(x)
                finally:
                    _t2.set_p(prev)
                p1 = torch.cuda.Event(enable_timing=True); p1.record()
                S["q"].append((idx, bs, p0, p1, tc, inf, "probe"))
            except Exception as e:
                _log(f"probe failed {e!r}")
        _drain()
        return out
    mod.DecodeCudaGraphRunner.execute = execute
    _log(f"DecodeCudaGraphRunner.execute: step log{' + D probe every %d steps' % PROBE_EVERY if PROBE_EVERY else ''}")


# ---------------------------------------------------------------- rank check + heartbeat
def patch_scheduler(mod):
    import torch
    import torch.distributed as dist
    cls = mod.Scheduler
    o = cls.run_batch

    def run_batch(self, batch, *a, **k):
        if S["sched"] is None:
            S["sched"] = self
            _start_watchdog()
        try:
            reqs = getattr(batch, "reqs", None) or []
            fm = str(getattr(batch, "forward_mode", ""))
            body = "|".join(f"{r.rid}:{len(r.output_ids)}:{r.output_ids[-1] if r.output_ids else -1}" for r in reqs)
            c = zlib.crc32(f"{fm}#{body}".encode())
        except Exception as e:
            c = 0; _log(f"crc failed {e!r}")
        if _tkind() == "main":
            S["last_batch_t"] = time.time()
            S["crc"] = zlib.crc32(f"{S['crc']}:{c}".encode()); S["nb"] += 1
            if _t2.ST["tp"] > 1 and _t2.ST["cpu"] is not None and S["nb"] % CHECK_EVERY == 0:
                t0 = time.perf_counter()
                x = torch.tensor([float(S["crc"]), -float(S["crc"])], dtype=torch.float64)
                dist.all_reduce(x, op=dist.ReduceOp.MIN, group=_t2.ST["cpu"])
                S["checks"] += 1
                if x[0].item() != -x[1].item():
                    S["mism"] += 1
                    _log(f"RANK MISMATCH at scheduler batch {S['nb']}: crc min {x[0].item():.0f} max {-x[1].item():.0f}")
                    if os.environ.get("VP_TP2_CHECK_EXIT") == "1":
                        faulthandler.dump_traceback(all_threads=True); os._exit(9)
                S["check_us"] += (time.perf_counter() - t0) * 1e6
        else:
            with S["lock"]:
                if S["pf_f"] is None and PFX:
                    S["pf_f"] = _open("pf.csv", "kind,thread,bs,crc,t\n")
                if S["pf_f"] is not None:
                    S["pf_f"].write(f"pf,{_tkind()},{len(getattr(batch, 'reqs', []) or [])},{c},{time.perf_counter():.6f}\n")
        return o(self, batch, *a, **k)
    cls.run_batch = run_batch
    _log(f"Scheduler.run_batch: rank check every {CHECK_EVERY} scheduler batches, heartbeat")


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
    rec = {"t": time.time(), "iters": len(h), "dec_steps": nd, "dec_step_us_mean": step,
           "checks": S["checks"], "mismatch": S["mism"], "check_us_total": S["check_us"], "cross": S["cross"],
           "flag_bad": S["flag_bad"], "tp": _t2.ST["tp"]}
    if h:
        us = sorted(x[0] for x in h)
        rec.update(calls_per_iter=sum(x[1] for x in h) / len(h), agree_us_p50=us[len(us) // 2], agree_us_p90=us[int(0.9 * len(us))],
                   agree_us_mean=sum(us) / len(us), iter_wall_us_mean=sum(x[2] for x in h) / len(h),
                   agree_us_total=sum(us))
        if nd > 1:
            rec["agree_us_per_dec_step"] = rec["agree_us_total"] / nd
            rec["agree_share_of_dec_step"] = rec["agree_us_per_dec_step"] / step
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
                        if os.environ.get("VP_TP2_HANG_EXIT") == "1":
                            os._exit(7)
                else:
                    dumped = False
                if time.time() - last_rep >= REPORT_S:
                    last_rep = time.time()
                    _report()
                    tab = sorted(S["use"].items(), key=lambda kv: -kv[1])
                    _log(f"group use table ({len(tab)} combos, cross {S['cross']}): " +
                         "; ".join(f"{k[0]}/p{int(k[1])}/{k[2]}/{k[3]}/{k[4]}/{k[5]}/cap{int(k[6])}={v}" for k, v in tab[:16]))
            except Exception as e:
                _log(f"watchdog error {e!r}")
    threading.Thread(target=loop, daemon=True, name="vp_tp2_watchdog").start()
    _log(f"watchdog: hang {HANG_S:.0f} s, reports every {REPORT_S:.0f} s")
