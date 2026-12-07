"""pq_bench.py — PRIO deadlock H1/H2 microbench (pd/MULTIGPU_P2_DESIGN.md section 27). One GPU, no SGLang.

H1 = the P and D streams land on the same hardware work queue (connection), so P work enqueued after the spinning
D all-reduce cannot start even though SMs are free, P launches back up until the launch call blocks, and a third
thread's cuEventCreate blocks behind it (the CPU edge seen in the hang).

stall mode, per sub-run:
  D = self-terminating spinner (132 x 256, like the custom all-reduce) replayed from a CUDA graph on the D stream;
  P thread = replays a CUDA graph of 8 tick kernels (or launches them directly) every ~0.3 ms on the P stream;
  E thread = torch.cuda.Event(enable_timing=True).record() every ~1 ms (a fresh cuEventCreate each time, like the probe).
  Measured: P tick rate before the spin (base) and inside the middle 60% of the spin window (win), the longest P launch
  call and the longest E create+record that started inside the spin window, and when the D stream drained.
prio mode: D probe (132 x 256, 20 us) latency, launch -> stream idle, alone vs with a P load of 4-wave 100 us kernels.

Layouts (how D and P streams are created):
  raw:G:PR  D first, then G filler streams, then P (cudaStreamCreateWithPriority). PR=1: D at the top priority, P and
            fillers at 0 (the server's combination); PR=0: everything at 0.
  torch:K   the server's sequence: K torch.cuda.Stream() calls, then prefill = Stream(lo), decode = Stream(hi), then the
            fence-4 side stream Stream()  (ph41t.py VP_PDMUX_OVERLAP branch + alloc_side). D = decode, P = prefill.
  gctx:PR   two green contexts, each over the WHOLE SM set (no partition); P in one, D in the other.
CUDA_DEVICE_MAX_CONNECTIONS is set by the caller before python starts; this script logs what it saw and checks that
CUDA was not initialised before that point.
"""
import argparse
import ctypes
import json
import os
import statistics
import sys
import threading
import time

ENV_CONN = os.environ.get("CUDA_DEVICE_MAX_CONNECTIONS")
import torch  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--lib", required=True)
ap.add_argument("--mode", default="stall", choices=["stall", "prio"])
ap.add_argument("--layouts", required=True, help="comma list; torch:K must be alone (pool order)")
ap.add_argument("--spin_ms", type=float, default=3000.0)
ap.add_argument("--plaunch", default="graph", choices=["graph", "direct"])
ap.add_argument("--tag", default="")
ap.add_argument("--rep", type=int, default=0)
ap.add_argument("--dsucc", type=int, default=0, help="v2 (section 31): tiny kernels queued AFTER the spinner in the same D graph "
                "(the decode graph has many kernels behind the custom all-reduce, each waiting for it in stream order)")
A = ap.parse_args()

INIT_BEFORE = torch.cuda.is_initialized()
L = ctypes.CDLL(A.lib)
for f in ("pq_spin", "pq_tick", "pq_query", "pq_sync"):
    getattr(L, f).restype = ctypes.c_int
L.pq_spin.argtypes = [ctypes.c_ulonglong, ctypes.c_ulonglong, ctypes.c_int, ctypes.c_int]
L.pq_tick.argtypes = [ctypes.c_ulonglong, ctypes.c_ulonglong]
L.pq_query.argtypes = [ctypes.c_ulonglong]
L.pq_sync.argtypes = [ctypes.c_ulonglong]
L.pq_stream.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_ulonglong)]
L.pq_gc_full.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_ulonglong)]
L.pq_probe_us.restype = ctypes.c_double
L.pq_probe_us.argtypes = [ctypes.c_ulonglong, ctypes.c_ulonglong, ctypes.c_int, ctypes.c_int]
torch.cuda.init()
LO, HI = torch.cuda.Stream.priority_range()
NSM = torch.cuda.get_device_properties(0).multi_processor_count


def raw_stream(prio):
    h = ctypes.c_ulonglong(0)
    e = L.pq_stream(prio, ctypes.byref(h))
    assert e == 0, e
    return h.value


def make_layout(spec):
    kind, *rest = spec.split(":")
    if kind == "raw":
        g, pr = int(rest[0]), int(rest[1])
        d = raw_stream(HI if pr else 0)
        for _ in range(g):
            raw_stream(0)
        p = raw_stream(LO if pr else 0)
        return d, p, {}
    if kind == "torch":
        k = int(rest[0])
        keep = [torch.cuda.Stream() for _ in range(k)]
        ps, ds = torch.cuda.Stream(priority=LO), torch.cuda.Stream(priority=HI)
        side = torch.cuda.Stream()
        keep += [ps, ds, side]
        return ds.cuda_stream, ps.cuda_stream, {"keep": keep}
    if kind == "gctx":
        pr = int(rest[0])
        out = (ctypes.c_ulonglong * 2)()
        rc = L.pq_gc_full(LO if pr else 0, HI if pr else 0, out)
        if rc < 0:
            return None, None, {"gc_rc": rc}
        return out[1], out[0], {"gc_rc": rc}
    raise SystemExit(f"bad layout {spec}")


def capture(stream_h, fn):
    """CUDA graph of fn() on the stream; returns a launcher. Falls back to direct launches if capture fails
    (recorded in the result as graph_fallback)."""
    s = torch.cuda.ExternalStream(stream_h)
    try:
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            fn()

        def go():
            with torch.cuda.stream(s):
                g.replay()
        return go, False
    except Exception as ex:
        FALLBACK.append(repr(ex)[:200])
        torch.cuda.synchronize()
        return fn, True


FALLBACK = []


def run_stall(spec, d, p):
    spin_s = A.spin_ms / 1e3
    cnt = torch.zeros(1, dtype=torch.int64, pin_memory=True)
    cptr = cnt.data_ptr()
    rd = lambda: ctypes.c_uint64.from_address(cptr).value  # noqa: E731
    dcnt = torch.zeros(1, dtype=torch.int64, pin_memory=True)
    dptr = dcnt.data_ptr()
    d_launch, _ = capture(d, lambda: [L.pq_spin(d, int(A.spin_ms * 1e6), NSM, 256)] + [L.pq_tick(d, dptr) for _ in range(A.dsucc)])
    if A.plaunch == "graph":
        p_launch, _ = capture(p, lambda: [L.pq_tick(p, cptr) for _ in range(8)])
    else:
        def p_launch():
            for _ in range(8):
                L.pq_tick(p, cptr)
    e_stream = torch.cuda.ExternalStream(raw_stream(0))
    torch.cuda.synchronize()
    stop = threading.Event()
    prec, erec = [], []

    def p_loop():
        while not stop.is_set():
            t = time.perf_counter(); p_launch(); prec.append((t, time.perf_counter() - t)); time.sleep(0.0003)

    def e_loop():
        while not stop.is_set():
            t = time.perf_counter(); ev = torch.cuda.Event(enable_timing=True); ev.record(e_stream)
            erec.append((t, time.perf_counter() - t)); del ev; time.sleep(0.001)

    tp, te = threading.Thread(target=p_loop, daemon=True), threading.Thread(target=e_loop, daemon=True)
    tp.start(); te.start()
    time.sleep(0.4); c0, t0 = rd(), time.perf_counter(); time.sleep(0.5); c1, t1 = rd(), time.perf_counter()
    base = (c1 - c0) / (t1 - t0)
    ts = time.perf_counter()
    d_launch()
    tl = time.perf_counter() - ts
    time.sleep(max(0.0, ts + 0.2 * spin_s - time.perf_counter())); ca, ta = rd(), time.perf_counter()
    time.sleep(max(0.0, ts + 0.8 * spin_s - time.perf_counter())); cb, tb = rd(), time.perf_counter()
    dq = None
    while time.perf_counter() - ts < spin_s + 10:
        if L.pq_query(d) == 0:
            dq = time.perf_counter() - ts; break
        time.sleep(0.0005)
    time.sleep(0.3); stop.set()
    tp.join(timeout=15); te.join(timeout=15)
    stuck = tp.is_alive() or te.is_alive()
    win = (cb - ca) / (tb - ta)
    inwin = lambda rec: max([dt for t, dt in rec if ts <= t <= ts + spin_s] or [0.0])  # noqa: E731
    mpl, mev = inwin(prec), inwin(erec)
    ratio = win / base if base > 0 else None
    cls = "stall" if cb == ca else ("progress" if ratio is not None and ratio >= 0.5 else "partial")
    return {"base_tick_per_s": round(base, 1), "win_tick_per_s": round(win, 1), "win_ratio": None if ratio is None else round(ratio, 4),
            "win_ticks": cb - ca, "class": cls, "max_p_launch_ms": round(mpl * 1e3, 2), "max_ev_ms": round(mev * 1e3, 2),
            "p_launch_blocked": mpl >= 0.5 * spin_s, "ev_blocked": mev >= 0.5 * spin_s,
            "full_signature": cb == ca and mpl >= 0.5 * spin_s and mev >= 0.5 * spin_s,
            "d_launch_ms": round(tl * 1e3, 2), "d_drain_ms": None if dq is None else round(dq * 1e3, 1), "threads_stuck": stuck,
            "n_p_launch": len(prec), "n_ev": len(erec)}


def run_prio(spec, d, p):
    stop = threading.Event()

    def probe(n):
        out = []
        for _ in range(n):
            out.append(L.pq_probe_us(d, 20000, NSM, 256)); time.sleep(0.002)
        return out

    def load():
        while not stop.is_set():
            for _ in range(4):
                L.pq_spin(p, 100000, NSM * 8 * 4, 256)
            L.pq_sync(p)

    probe(10)
    alone = probe(50)
    th = threading.Thread(target=load, daemon=True); th.start(); time.sleep(0.2)
    loaded = probe(50)
    stop.set(); th.join(timeout=15)
    ma, ml = statistics.median(alone), statistics.median(loaded)
    return {"alone_us_p50": round(ma, 1), "loaded_us_p50": round(ml, 1), "loaded_us_p90": round(sorted(loaded)[44], 1),
            "prio_ratio": round(ml / ma, 3), "load_stuck": th.is_alive()}


specs = A.layouts.split(",")
for spec in specs:
    rec = {"tag": A.tag, "rep": A.rep, "mode": A.mode, "layout": spec, "plaunch": A.plaunch, "conn_env": ENV_CONN,
           "cuda_init_before_env_read": INIT_BEFORE, "prio_range": [LO, HI], "spin_ms": A.spin_ms, "dsucc": A.dsucc}
    try:
        d, p, info = make_layout(spec)
        rec.update({k: v for k, v in info.items() if k != "keep"})
        FALLBACK.clear()
        if d is None:
            rec["class"] = "n/a"
        else:
            rec.update(run_stall(spec, d, p) if A.mode == "stall" else run_prio(spec, d, p))
        if FALLBACK:
            rec["graph_fallback"] = list(FALLBACK)
    except Exception as ex:  # a failed sub-run is data, not a crash of the whole arm
        rec["error"] = repr(ex)
    print(json.dumps(rec), flush=True)
    torch.cuda.synchronize()
