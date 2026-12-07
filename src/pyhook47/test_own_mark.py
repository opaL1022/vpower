"""Offline unit test of bwa_tp2's layer mark (pd/MULTIGPU_P2_DESIGN.md 47; 0 SU, CPU only, no torch / sglang / CUDA needed).
run: python3 test_own_mark.py            (exit 0 = PASS; runs each mode in its own subprocess, the mode is read at import)
Drives the REAL wrappers bwa_tp2 installs -- every entry of bwa_tp2._TG is applied to a fake module of the same name, as the
import finder would -- with a stub torch (thread-local current stream, a capture flag), a fake GroupCoordinator whose all_reduce
records the collective, and a recording pacer (pace47.Pacer47 / pace.Pacer replaced by a stub that logs its kernel launches).
A fake prefill = fbsp -> 3 layers of [attention break (FlashAttentionBackend.forward_extend), 2 prefill-group all-reduces].
  own: the PrefillCudaGraphRunner hook allocates the pacer before capture; a captured prefill graph (main thread, P flag set,
       capturing) gets stop / coll / start for every all-reduce; fbsp launches nothing; first break -> wreset; each all-reduce ->
       wstop, coll, wstart; later breaks -> pace_own; a decode-thread all-reduce -> coll only; duty 1.0 -> breaks launch nothing
       and the next paced break resets; capture before the pacer exists raises.
  old: GroupCoordinator.all_reduce is the original function; fbsp -> mark; every break -> pace_rel, mark; all-reduces -> coll
       only (989646 behaviour)."""
import os
import subprocess
import sys
import threading
import types

HERE = os.path.dirname(os.path.abspath(__file__))
FAIL = []


def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg, flush=True)
    if not cond:
        FAIL.append(msg)


# ---------------------------------------------------------------- stubs
LOG = []          # (thread kind, event)
_tl = threading.local()
CAP = {"on": False}


class Stream:
    def __init__(self, p): self.cuda_stream = p


PRE, DEC = Stream(111), Stream(222)


class Event:
    def __init__(self, *a, **k): pass
    def record(self, *a): pass
    def synchronize(self): pass
    def query(self): return True
    def elapsed_time(self, o): return 0.0


def make_torch():
    t = types.ModuleType("torch")
    t.cuda = types.SimpleNamespace(current_stream=lambda: getattr(_tl, "s", PRE), Event=Event,
                                   is_current_stream_capturing=lambda: CAP["on"])
    t.compiler = types.SimpleNamespace(is_compiling=lambda: False)
    return t


def kind():
    return getattr(_tl, "kind", "main")


class RecPacer:
    """pace.Pacer / pace47.Pacer47 stand-in: slot values as set_rel, every kernel launch logged with the stream it went to."""
    n_made = 0

    def __init__(self, *a, **k):
        RecPacer.n_made += 1; self.a = [0, 0, 0, 0]

    def set_rel(self, slot, duty): self.a[slot] = 0 if duty >= 1.0 else round((1.0 / duty - 1.0) * 65536)
    def get(self, slot): return self.a[slot]

    def _l(self, nm, s, slot):
        LOG.append((kind(), nm + ("@cap" if CAP["on"] else ""), s.cuda_stream, slot))
    def mark(self, s, slot=0): self._l("mark", s, slot)
    def pace_rel(self, s, slot=0): self._l("pace_rel", s, slot)
    def wstop(self, s, slot=0): self._l("wstop", s, slot)
    def wstart(self, s, slot=0): self._l("wstart", s, slot)
    def pace_own(self, s, slot=0): self._l("pace_own", s, slot)
    def wreset(self, s, slot=0): self._l("wreset", s, slot)


# ---------------------------------------------------------------- ctypes layer (modes *_ct): the REAL pace.Pacer / pace47.Pacer47
# over a fake shared library. Every launcher's arguments are checked against the extern "C" signature parsed from the .cu files.
import ctypes
import re

SLOTS_D, MARKS_D, WACC_D, CALIB_D = 0x5100, 0x3A00, 0x7C00, 0x6600
_HOST = []   # host-mapped stand-ins (Pacer maps the vpp_alloc host pointer with from_address)
KNAME = {"vpp_mark": "mark", "vpp_pace_rel": "pace_rel", "vpp47_wstop": "wstop", "vpp47_wstart": "wstart",
         "vpp47_pace_own": "pace_own", "vpp47_wreset": "wreset"}


def cu_sigs():
    src = open(os.path.join(HERE, "..", "pyhook43", "vp_pace.cu")).read() + open(os.path.join(HERE, "vp_pace47.cu")).read()
    sig = {}
    for nm, args in re.findall(r'extern "C" int (\w+)\(([^)]*)\)', src):
        sig[nm] = [a.strip().split()[-1].lstrip("*") for a in args.split(",") if a.strip()]
    return sig


class FakeLib:
    def __init__(self, path):
        self.path = path; self.sig = cu_sigs(); self.n_alloc = 0; self.bad = []

    def __getattr__(self, nm):
        if nm not in self.sig:
            raise AttributeError(f"{nm} not exported by the .cu sources")
        names = self.sig[nm]

        def f(*args):
            if len(args) != len(names):
                self.bad.append((nm, "argc", len(args), names)); return 1
            if nm == "vpp_alloc":
                n = args[0]; buf = (ctypes.c_ulonglong * n)(); _HOST.append(buf)
                args[1]._obj.value = ctypes.addressof(buf)
                args[2]._obj.value = SLOTS_D if self.n_alloc == 0 else CALIB_D
                self.n_alloc += 1; return 0
            if nm == "vpp_marks":
                args[1]._obj.value = MARKS_D; return 0
            if nm == "vpp47_acc":
                args[1]._obj.value = WACC_D; return 0
            exp = {"marks": MARKS_D, "acc": WACC_D, "dev": SLOTS_D, "slot": 0, "nslots": 4}
            v = {}
            for a, n_ in zip(args, names):
                v[n_] = a.value if isinstance(a, ctypes.c_void_p) else a
            for n_, want in exp.items():
                if n_ in v and v[n_] != want:
                    self.bad.append((nm, n_, v[n_], want))
            if nm in KNAME:
                LOG.append((kind(), KNAME[nm] + ("@cap" if CAP["on"] else ""), v.get("s"), v.get("slot")))
            return 0
        return f


def fake_modules(t2):
    ps = types.ModuleType("sglang.srt.distributed.parallel_state")

    class GroupCoordinator:
        def __init__(self, name): self.unique_name = name; self.world_size = 2
        def all_reduce(self, x):
            LOG.append((kind(), "coll:" + self.unique_name, getattr(_tl, "s", PRE).cuda_stream, None))
            return x
    ps.GroupCoordinator = GroupCoordinator
    ps.ORIG_AR = GroupCoordinator.all_reduce
    fa = types.ModuleType("sglang.srt.layers.attention.flashattention_backend")

    class FlashAttentionBackend:
        def forward_extend(self, q, k, v, layer, fb):
            LOG.append((kind(), "attn", getattr(_tl, "s", PRE).cuda_stream, None))
            return q
    fa.FlashAttentionBackend = FlashAttentionBackend
    tw = types.ModuleType("sglang.srt.managers.tp_worker")
    D, P = GroupCoordinator("tp:0"), GroupCoordinator("pdmux_prefill_tp:0")

    def get_tp_group():   # tp2_route router stand-in: the P group when the thread's flag is set
        return P if t2.is_p() else D

    class Q:
        shape = (512, 32, 128)

    def model(fb, nl=3, attn=True):
        for i in range(nl):
            if attn:   # breakable graph: the attention break runs eagerly at replay, not during capture
                fa.FlashAttentionBackend().forward_extend(Q(), None, None, i, fb)
            get_tp_group().all_reduce("o_proj")
            get_tp_group().all_reduce("moe")

    class TpModelWorker:
        def forward_batch_split_prefill(self, batch):
            model(batch)
            return "res"
    tw.TpModelWorker = TpModelWorker
    pcr = types.ModuleType("sglang.srt.model_executor.runner.prefill_cuda_graph_runner")

    class PrefillCudaGraphRunner:
        def __init__(self, bwa):
            self.pacer_at_init = bwa._B["pacer"]
            CAP["on"] = True   # capture of one size: segments without the attention bodies
            try:
                model(None, attn=False)
            finally:
                CAP["on"] = False
    pcr.PrefillCudaGraphRunner = PrefillCudaGraphRunner
    pc = types.ModuleType("sglang.srt.multiplex.pdmux_context")
    pc.STREAM_GROUPS = [(PRE, DEC)]
    return {m.__name__: m for m in (ps, fa, tw, pcr, pc)}, model


def run_mode(mode_arg):
    mode, ct = mode_arg.split("_")[0], mode_arg.endswith("_ct")
    os.environ.update(VP_BWA="1", VP_BWA_REVERSE="1", VP_BWA_MARK=mode, VP_PACE47_LIB="/nonexistent/vp_pace47.so",
                      VP_PACE_LIB="/nonexistent/vp_pace.so", VP_BWA_LEAD_K="4")
    for k in ("VP_BWA_CALIB", "VP_BWA_PACE", "VP_BWA_SMAXIS", "VP_BWA_LADDER"):
        os.environ.pop(k, None)
    sys.modules["torch"] = make_torch()
    if ct:   # real pace.Pacer (pyhook43) / pace47.Pacer47 over the fake library
        sys.path.append(os.path.join(HERE, "..", "pyhook43"))
        LIBS = []
        ctypes.CDLL = lambda path, *a, **k: LIBS.append(FakeLib(path)) or LIBS[-1]
    else:
        for nm in ("pace", "pace47"):
            m = types.ModuleType(nm); m.Pacer = m.Pacer47 = RecPacer; sys.modules[nm] = m
    sys.path.insert(0, HERE)
    import tp2_route as t2
    import bwa_tp2 as B
    mods, model = fake_modules(t2)
    for nm, m in mods.items():
        sys.modules[nm] = m
        parts = nm.split(".")
        for i in range(1, len(parts)):   # parent packages, attribute chain (import a.b.c as x needs them)
            pn = ".".join(parts[:i])
            if pn not in sys.modules:
                sys.modules[pn] = types.ModuleType(pn); sys.modules[pn].__path__ = []
        for i in range(len(parts) - 1, 0, -1):
            setattr(sys.modules[".".join(parts[:i])], parts[i], sys.modules[".".join(parts[:i + 1])])
    B.install({"_VP_YK": [0, 0.0, None, None]}, finder=False)
    applied = sorted(nm for nm in B._TG if nm in mods)
    for nm in applied:   # what the import finder does on import of each target
        B._TG[nm](mods[nm])
    B._B["started"] = True   # no controller in this test
    ps = mods["sglang.srt.distributed.parallel_state"]
    tw = mods["sglang.srt.managers.tp_worker"]

    def on_worker(fn):
        def body():
            _tl.kind = "worker"; _tl.s = PRE; t2.set_p(True)
            fn()
        th = threading.Thread(target=body, name="prefill_worker"); th.start(); th.join()

    def decode_ar():
        def body():
            _tl.kind = "decode"; _tl.s = DEC
            ps.GroupCoordinator("tp:0").all_reduce("dec")
        th = threading.Thread(target=body); th.start(); th.join()

    def ev(log):
        return [e[1] for e in log]
    print(f"== mode {mode}: _TG targets applied {applied}")
    if mode == "own":
        check(ps.GroupCoordinator.all_reduce is not ps.ORIG_AR, "own: GroupCoordinator.all_reduce wrapped")
        # capture before the pacer exists must raise
        t2.set_p(True); CAP["on"] = True
        try:
            ps.GroupCoordinator("pdmux_prefill_tp:0").all_reduce("x"); raised = False
        except RuntimeError:
            raised = True
        CAP["on"] = False; t2.set_p(False)
        check(raised and B._B["pacer"] is None, "own: a captured prefill all-reduce with no pacer raises (no graph without stop/start)")
        LOG.clear()
        # prefill graph capture on the main thread under the P flag (ph41tb _pg_pcr sets it)
        pp = t2.set_p(True)
        r = mods["sglang.srt.model_executor.runner.prefill_cuda_graph_runner"].PrefillCudaGraphRunner(B)
        t2.set_p(pp)
        check(r.pacer_at_init is not None and (len(LIBS) == 1 and type(r.pacer_at_init).__name__ == "Pacer47" if ct
                                                else RecPacer.n_made == 1),
              "own: pacer allocated by the PrefillCudaGraphRunner hook BEFORE capture" + (" (real Pacer47, one library load)" if ct else ""))
        exp = ["wstop@cap", "coll:pdmux_prefill_tp:0", "wstart@cap"] * 6
        check(ev(LOG) == exp, f"own: captured graph = stop/coll/start x 6 all-reduces (got {ev(LOG)[:6]}...)")
        check(B._AR["cap"] == 6 and B._AR["eager"] == 0, f"own: capture counter 6, eager 0 ({B._AR})")
        B._apply(B.LADDER.index("pm40")); f = B._B["pacer"].get(0)
        check(f == round(1.5 * 65536), f"own: pm40 -> f {f}")
        LOG.clear()
        on_worker(lambda: tw.TpModelWorker().forward_batch_split_prefill(types.SimpleNamespace(extend_num_tokens=512)))
        layer1 = ["wreset", "attn"] + ["wstop", "coll:pdmux_prefill_tp:0", "wstart"] * 2
        later = ["pace_own", "attn"] + ["wstop", "coll:pdmux_prefill_tp:0", "wstart"] * 2
        got = ev(LOG)
        check(got == layer1 + later + later, "own: fbsp nothing; break1 -> wreset; each all-reduce -> wstop, coll, wstart; "
              "breaks 2, 3 -> pace_own\n     got " + str(got))
        check(all(e[2] == PRE.cuda_stream and e[0] == "worker" for e in LOG), "own: every launch on the prefill stream, prefill thread")
        check(B._AR["eager"] == 6, f"own: eager counter 6 ({B._AR})")
        LOG.clear(); decode_ar()
        check(ev(LOG) == ["coll:tp:0"], f"own: decode-thread all-reduce -> collective only, no kernels ({ev(LOG)})")
        # duty 1.0 mid-prefill: unpaced breaks launch nothing, the next paced break resets (no pace on accumulated W)
        LOG.clear()

        def pf_switch():
            # the rung changes right before break 2 (Y1, f = 0) and back before break 3 (pm40), outside the break wrapper
            # (as tp2_route.snap applies it on the main thread between breaks)
            cls = mods["sglang.srt.layers.attention.flashattention_backend"].FlashAttentionBackend
            w = cls.forward_extend; n = {"i": 0}

            def outer(self, *a, **k):
                n["i"] += 1
                if n["i"] == 2:
                    B._apply(B.LADDER.index("Y1"))
                elif n["i"] == 3:
                    B._apply(B.LADDER.index("pm40"))
                return w(self, *a, **k)
            cls.forward_extend = outer
            try:
                tw.TpModelWorker().forward_batch_split_prefill(types.SimpleNamespace(extend_num_tokens=512))
            finally:
                cls.forward_extend = w
        on_worker(pf_switch)
        got = [e for e in ev(LOG) if not e.startswith("coll") and e not in ("wstop", "wstart", "attn")]
        check(got == ["wreset", "wreset"], f"own: pm40 / Y1 / pm40 breaks -> wreset, (nothing), wreset (got {got})")
    else:
        check(ps.GroupCoordinator.all_reduce is ps.ORIG_AR, "old: GroupCoordinator.all_reduce is the original function")
        check(applied == ["sglang.srt.layers.attention.flashattention_backend", "sglang.srt.managers.tp_worker"],
              "old: no parallel_state / prefill graph runner hook")
        LOG.clear()
        pp = t2.set_p(True)
        mods["sglang.srt.model_executor.runner.prefill_cuda_graph_runner"].PrefillCudaGraphRunner(B)
        t2.set_p(pp)
        check(ev(LOG) == ["coll:pdmux_prefill_tp:0"] * 6, "old: captured graph = collectives only")
        B._apply(B.LADDER.index("pm40"))
        LOG.clear()
        on_worker(lambda: tw.TpModelWorker().forward_batch_split_prefill(types.SimpleNamespace(extend_num_tokens=512)))
        lay = ["attn", "coll:pdmux_prefill_tp:0", "coll:pdmux_prefill_tp:0"]
        got = ev(LOG)
        check(got == ["mark"] + (["pace_rel", "mark"] + lay) * 3, "old: fbsp -> mark; each break -> pace_rel, mark; all-reduces bare"
              "\n     got " + str(got))
        LOG.clear(); decode_ar()
        check(ev(LOG) == ["coll:tp:0"], "old: decode-thread all-reduce -> collective only")
    if ct:
        lib = LIBS[0] if LIBS else None
        check(lib is not None and os.path.basename(lib.path) == ("vp_pace47.so" if mode == "own" else "vp_pace.so"),
              f"{mode}_ct: library loaded from {'VP_PACE47_LIB' if mode == 'own' else 'VP_PACE_LIB'} ({lib.path if lib else None})")
        check(lib is not None and not lib.bad, f"{mode}_ct: every launcher got (stream, slots, marks, acc, slot, nslots) in the "
              f"order of its extern \"C\" signature (mismatches {lib.bad if lib else None})")
    print(f"MODE {mode_arg} {'PASS' if not FAIL else 'FAIL'} {FAIL}", flush=True)
    return 0 if not FAIL else 1


if __name__ == "__main__":
    if len(sys.argv) > 1:
        sys.exit(run_mode(sys.argv[1]))
    rc = 0
    for m in ("own", "old", "own_ct", "old_ct"):
        p = subprocess.run([sys.executable, os.path.abspath(__file__), m], capture_output=True, text=True)
        sys.stdout.write("".join(l + "\n" for l in p.stdout.splitlines()))
        sys.stdout.write("".join("   | " + l + "\n" for l in p.stderr.splitlines() if "[vp_" in l or "Error" in l or "Trace" in l))
        rc |= p.returncode
    print("TEST_OWN_MARK", "PASS" if rc == 0 else "FAIL")
    sys.exit(rc)
