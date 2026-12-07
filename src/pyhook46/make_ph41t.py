"""Generate src/pyhook46/ph41t.py from src/pyhook41/sitecustomize.py (pyhook41 itself is not modified). 0 SU; run once, commit both.
pd/MULTIGPU_P2_DESIGN.md 1.3 and 1.4. Every substitution is asserted to match exactly once, so a changed pyhook41 makes this script
fail instead of producing a silently different hook. With tp_size == 1 every helper of tp2_route returns the local value, so the
generated hook behaves as pyhook41.
  S1  import tp2_route as _t2
  S2  loop top: _t2.tick() (shared clock, per-iteration cost record) and _t2.stamp(waiting_queue) after receiving requests
  S3  deferred free: release exactly the AGREED number of ready entries (MIN over ranks of the local ready-prefix length)
  S4-S7  every time-based scheduling decision (adaptive chunking, short-first aging, parking) reads the shared clock and the
      shared per-request stamp instead of perf_counter / wait_queue_entry_time
  S8  pipelined middle chunk hand-off: the whole local condition is agreed (one call, reached only through agreed state)
  S9  mid-chunk queue pop: agreed
  S10 merge of a finished prefill: the whole local condition (done and (err or event done)) is agreed
  S11 decode-yield knobs and the non-overlap decoupled loop refuse tp > 1 (rank-local decisions not covered)
  S12 prefill CUDA graph capture runs with the thread's P flag set (P group's CA / pynccl baked into the graph)
  S13 VP_PRIO_GCTX=1: PRIO streams in two whole-GPU green contexts (fix (h), P2 section 32)
  S14 references (xstate, alloc_side) for the watchdog's post-hang state query
usage: python3 make_ph41t.py   (prints the md5 of the source and of the output)
"""
import hashlib
import os

here = os.path.dirname(os.path.abspath(__file__))
src = os.path.join(here, "..", "pyhook41", "sitecustomize.py")
dst = os.path.join(here, "ph41t.py")
s = open(src).read()
SUBS = [
    # S1
    ("_VP_INFLIGHT = [0]\n",
     "_VP_INFLIGHT = [0]\nimport tp2_route as _t2   # pyhook46\n"),
    # S2
    ("        while True:\n            set_status(False)\n            flush_deferred()\n"
     "            self.process_input_requests(self.request_receiver.recv_requests())\n",
     "        while True:\n            set_status(False)\n"
     "            _t2.snap(job, mid_q[0] if mid_q else None, _vp_dfr_n)   # pyhook46 v2: ONE agreement per iteration (design 7)\n"
     "            flush_deferred()\n"
     "            self.process_input_requests(self.request_receiver.recv_requests())\n"
     "            _t2.stamp(self.waiting_queue)   # pyhook46: decision time stamp of new requests\n"),
    # S3
    ('                q = dfr["q"]; kv_done = False\n                while q and (force or _ready(q[0])):\n',
     '                q = dfr["q"]; kv_done = False\n'
     '                _n = len(q) if force else _t2.take_dfr(_vp_dfr_n)   # pyhook46 v2: agreed ready prefix from the loop-top snapshot\n'
     '                while _n > 0:\n                    _n -= 1\n'),
    # S13 (v2) deferred-free ready-prefix helper for the loop-top snapshot, in both branches
    ('            def flush_deferred(force=False):\n                q = dfr["q"]; kv_done = False\n',
     '            def _vp_dfr_n():   # pyhook46 v2\n'
     '                return next((i for i, it in enumerate(dfr["q"]) if not _ready(it)), len(dfr["q"]))\n\n'
     '            def flush_deferred(force=False):\n                q = dfr["q"]; kv_done = False\n'),
    ('        else:\n            def flush_deferred(force=False):\n                return\n',
     '        else:\n            def _vp_dfr_n():   # pyhook46 v2\n                return 0\n\n'
     '            def flush_deferred(force=False):\n                return\n'),
    # S4
    ("                    _now3 = time.perf_counter(); _wt = 0\n",
     "                    _now3 = _t2.now(); _wt = 0   # pyhook46\n"),
    ('                        _t = getattr(q.time_stats, "wait_queue_entry_time", 0.0) or 0.0\n',
     '                        _t = _t2.t0(q)   # pyhook46\n'),
    # S5
    ("                    _now0 = time.perf_counter()\n",
     "                    _now0 = _t2.now()   # pyhook46\n"),
    ('(_now0 - getattr(q.time_stats, "wait_queue_entry_time", _now0)) * 1e3',
     '(_now0 - _t2.t0(q, _now0)) * 1e3'),
    # S6
    ("                    _now = time.perf_counter()\n                    def _age(q):\n",
     "                    _now = _t2.now()   # pyhook46\n                    def _age(q):\n"),
    ("                            return (_now - q.time_stats.wait_queue_entry_time) * 1e3\n",
     "                            return (_now - _t2.t0(q)) * 1e3\n"),
    # S7
    ('(time.perf_counter() - xstate.get("park_t0", time.perf_counter())) * 1e3 <= sjf_age',
     '(_t2.now() - xstate.get("park_t0", _t2.now())) * 1e3 <= sjf_age'),
    ('                        xstate.setdefault("park_t0", time.perf_counter())\n',
     '                        xstate.setdefault("park_t0", _t2.now())   # pyhook46\n'),
    # S8
    ('            if (pd_pipe and job is not None and job["done"].is_set() and "err" not in job and not job.get("mid")\n'
     '                    and self.chunked_req is not None and len(job["batch"].reqs) == 1\n'
     '                    and job["batch"].reqs[0] is self.chunked_req\n'
     '                    and (not pd_adapt4 or (job["ev"].query()\n'
     '                         and not any(len(q.origin_input_ids) <= adapt_short for q in self.waiting_queue)))):\n',
     '            if pd_pipe and job is not None and (_t2.sg("jdn", job) and not job.get("mid")   # pyhook46 v2\n'
     '                    and self.chunked_req is not None and len(job["batch"].reqs) == 1\n'
     '                    and job["batch"].reqs[0] is self.chunked_req\n'
     '                    and (not pd_adapt4 or (_t2.sg("jgpu", job)\n'
     '                         and not any(len(q.origin_input_ids) <= adapt_short for q in self.waiting_queue)))):\n'),
    # S9
    ('                job = mid_q.popleft() if (mid_q[0]["ev"].query() and _free) else None\n',
     '                job = mid_q.popleft() if (_t2.sg("mid", mid_q[0]) and _free) else None   # pyhook46 v2\n'),
    ('                _free = job is None or job["done"].is_set()\n',
     '                _free = job is None or _t2.sg("jd", job)   # pyhook46 v2\n'),
    # S10
    ('            # merge a finished prefill before forming the next decode batch\n'
     '            if job is not None and job["done"].is_set():\n'
     '                if "err" in job:\n'
     '                    raise job["err"]\n'
     '                if job["ev"].query():\n',
     '            # merge a finished prefill before forming the next decode batch\n'
     '            if job is not None and _t2.sg("jm", job):   # pyhook46 v2\n'
     '                if "err" in job:\n'
     '                    raise job["err"]\n'
     '                if True:   # pyhook46: completion agreed above\n'),
    # S11
    ('        pf_pw = float(os.environ.get("VP_PF_PWR_W", "0"))\n',
     '        pf_pw = float(os.environ.get("VP_PF_PWR_W", "0"))\n'
     '        _t2.forbid_tp(pf_k > 0 or pf_pw > 0 or pf_pause, "decode-yield knobs (VP_PF_YIELD_K / VP_PF_PWR_W / VP_PF_PAUSE)")   # pyhook46\n'),
    ("    def event_loop_pdmux_async(self):\n",
     "    def event_loop_pdmux_async(self):\n"
     '        _t2.forbid_tp(True, "the non-overlap decoupled loop (use VP_PDMUX_OVERLAP=1)")   # pyhook46\n'),
    # S12
    ('                prev = _PG_OWNER[0]; _PG_OWNER[0] = "prefill"\n'
     '                try:\n                    return _o(self, *a, **k)\n'
     '                finally:\n                    _PG_OWNER[0] = prev\n',
     '                prev = _PG_OWNER[0]; _PG_OWNER[0] = "prefill"\n'
     '                _pp = _t2.set_p(True)   # pyhook46: capture under the P group\n'
     '                try:\n                    return _o(self, *a, **k)\n'
     '                finally:\n                    _PG_OWNER[0] = prev\n                    _t2.set_p(_pp)\n'),
    # S13 (P2 section 32, fix (h)): VP_PRIO_GCTX=1 -> the PRIO prefill / decode streams live in two green contexts that each span
    # the WHOLE SM set (no partition; priorities kept), built on the rank's own device by VP_PQ_LIB's pq_gc_full_dev.
    ("                        _ps, _ds = torch.cuda.Stream(gpu_id, priority=lo), torch.cuda.Stream(gpu_id, priority=_dprio)\n",
     "                        if os.environ.get('VP_PRIO_GCTX') == '1':   # pyhook46 S13: fix (h)\n"
     "                            import ctypes as _ct\n"
     "                            from torch.cuda.streams import ExternalStream as _ES\n"
     "                            _pl = _ct.CDLL(os.environ['VP_PQ_LIB']); _pl.pq_gc_full_dev.restype = _ct.c_int\n"
     "                            _po = (_ct.c_ulonglong * 2)()\n"
     "                            _rc = _pl.pq_gc_full_dev(int(gpu_id), int(lo), int(_dprio), _po)\n"
     "                            if _rc < 0:\n"
     "                                raise RuntimeError(f'pq_gc_full_dev failed rc={_rc}')\n"
     "                            _dv = torch.device('cuda', int(gpu_id))\n"
     "                            _ps, _ds = _ES(stream_ptr=_po[0], device=_dv), _ES(stream_ptr=_po[1], device=_dv)\n"
     "                            print(f'[vp_pdmux] PRIO green ctx (h): device {int(gpu_id)} (current {torch.cuda.current_device()}), '\n"
     "                                  f'two whole-GPU green contexts of {_rc} SMs each, prefill prio {lo}, decode prio {_dprio}', file=sys.stderr, flush=True)\n"
     "                        else:\n"
     "                            _ps, _ds = torch.cuda.Stream(gpu_id, priority=lo), torch.cuda.Stream(gpu_id, priority=_dprio)\n"),
    # S14 (P2 section 32): references for the watchdog's post-hang state query (no driver call added on the hot path)
    ("        alloc_side = torch.cuda.Stream() if pd_fence4 else None\n",
     "        alloc_side = torch.cuda.Stream() if pd_fence4 else None\n"
     "        _t2.ST['vp_dbg'] = {'xstate': xstate, 'alloc_side': alloc_side}   # pyhook46 S14\n"),
]
for a, b in SUBS:
    n = s.count(a)
    assert n == 1, f"pattern found {n} times (expected 1): {a[:100]!r}"
    s = s.replace(a, b)
# no decision-relevant raw query / clock left in the overlap loop's merge / pipe / mid paths
assert 'if (mid_q[0]["ev"].query() and _free)' not in s
assert "while q and (force or _ready(q[0]))" not in s
assert "_t2.agree(" not in s and "_t2.agree_min(" not in s and "_t2.tick()" not in s   # v2: the snapshot is the only agreement
hdr = ("# GENERATED by src/pyhook46/make_ph41t.py from src/pyhook41/sitecustomize.py (md5 %s) -- do not edit; regenerate.\n"
       % hashlib.md5(open(src, "rb").read()).hexdigest())
open(dst, "w").write(hdr + s)
print("source md5", hashlib.md5(open(src, "rb").read()).hexdigest(), "output md5", hashlib.md5(open(dst, "rb").read()).hexdigest(),
      "substitutions", len(SUBS))
