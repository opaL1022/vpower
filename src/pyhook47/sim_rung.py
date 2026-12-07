"""Offline check of pyhook47's agreed BWA rung and agreed decode-yield decision (0 SU, CPU only; pd/MULTIGPU_P2_DESIGN.md 43,
validation step 1). run: <python with torch (CPU build is enough)> sim_rung.py [N]   (exit 0 = PASS)
Two processes (gloo on localhost), each runs N loop iterations shaped like ph41tb's overlap loop:
  - loop top: the REAL pyhook47 tp2_route.snap (one gloo MIN; carries rank 0's requested rung) -> the REAL bwa_tp2._apply is called
    by the agreed-rung callback (stub pacer; _VP_YK as ph41tb's);
  - the BWA layer is installed with the REAL bwa_tp2.install and started with the REAL bwa_tp2._start from a separate thread
    (first-prefill stand-in; VP_BWA_W=M2b, VP_BWA_FIXED=pmoe so the real controller thread idles): rank 0 must get a controller
    thread, rank 1 must not;
  - rank 0 additionally runs a fake controller thread that calls the REAL bwa_tp2._request with random hook-ladder indices at random
    times, in bursts (several changes within one iteration, and while the main thread is inside snap's collective);
  - a fake in-flight prefill job whose done / event flags flip at different wall times on the two ranks (rank-specific jitter);
    new jobs start and finished ones merge only on agreed state (shared RNG / snapshot), as in ph41tb;
  - a rank-specific jitter between snap and the yield decision, so live flags can change in between;
  - the yield decision is the condition text EXTRACTED from ph41tb.py and evaluated (not re-typed); kst["since"] follows ph41tb.
Also a tp 1 case (one process, no gloo): the real _start / _request apply directly (pyhook45 behaviour), snap agrees nothing.
Per iteration each rank records (applied rung, _VP_YK[0], yield decision). PASS needs identical sequences on both ranks, rung changes
inside iterations and inside snap, and no controller on rank 1. Negative control: the same run with the condition's agreed read
replaced by the live flags (pyhook46 ph41t's text) must produce at least one mismatch.
"""
import os
import random
import re
import socket
import sys
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PD = os.path.join(HERE, "..", "pd")
FAIL = []
AGREED = '_t2.sg("jm", job)'
LIVE = '(job["done"].is_set() and job["ev"].query())'


def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg, flush=True)
    if not cond:
        FAIL.append(msg)


def extract_cond():
    """the overlap loop's yield condition from the generated ph41tb.py (between `if (((_VP_YK[0]` and the closing `):` line)."""
    s = open(os.path.join(HERE, "ph41tb.py")).read()
    m = re.search(r"\n            if (\(\(\(_VP_YK\[0\] > 0 and kst.*?not self\.running_batch\.is_empty\(\)\)):\n", s, re.S)
    assert m, "yield condition not found in ph41tb.py"
    txt = m.group(1)
    assert s.count(txt) == 1 and txt.count(AGREED) == 1 and LIVE not in txt, "unexpected condition text"
    assert '                kst["since"] = kst["since"] + 1 if job is not None else 0\n' in s
    assert '                kst["since"] = 0\n                kst["yields"] += 1\n' in s
    return txt


class TFlag:   # threading.Event / CUDA event stand-in that becomes true at a wall time
    def __init__(self, t):
        self.t = t

    def is_set(self):
        return time.perf_counter() >= self.t

    query = is_set


class Pacer:   # pace.Pacer stub
    def __init__(self):
        self.a = [0, 0, 0, 0]

    def set_rel(self, slot, duty):
        self.a[slot] = 0 if duty >= 1.0 else round((1.0 / duty - 1.0) * 65536)

    def get(self, slot):
        return self.a[slot]


class Sched:
    class RB:
        def is_empty(self):
            return False
    waiting_queue = []
    running_batch = RB()


def rank_main(rank, port, n_it, seed, cond_txt, q, tmpd):
    os.environ.update(VP_BWA="1", VP_BWA_REVERSE="1", VP_BWA_W="M2b", VP_BWA_FIXED="pmoe", VP_BWA_CTRL_DIR=os.path.abspath(PD),
                      TMPDIR=tmpd)
    for k in ("VP_BWA_SMAXIS", "VP_BWA_LADDER", "VP_BWA_LOG", "VP_BWA_STEPLOG", "VP_BWA_SLO_FILE", "VP_BWA_TREF"):
        os.environ.pop(k, None)
    sys.path.insert(0, HERE)
    import torch.distributed as dist
    import tp2_route as t2
    import bwa_tp2
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=2)
    t2.ST.update(tp=2, rank=rank, cpu=dist.new_group(backend="gloo"))
    g41 = {"_VP_YK": [0, 0.0, None, None]}
    bwa_tp2.install(g41, finder=False)
    bwa_tp2._B["pacer"] = Pacer()
    # count slot writes and writes while the main thread is inside snap's collective
    IN = {"snap": False, "it": 0}
    W = {"n": 0, "in_snap": 0, "per_it": {}}
    o_req = t2.request_rung

    def request_rung(idx):
        W["n"] += 1
        W["in_snap"] += IN["snap"]
        W["per_it"][IN["it"]] = W["per_it"].get(IN["it"], 0) + 1
        o_req(idx)
    t2.request_rung = request_rung
    o_coll = t2._coll

    def _coll(vals, op_min=True):
        IN["snap"] = True
        try:
            time.sleep(0.00002)   # widen the in-collective window a little
            return o_coll(vals, op_min)
        finally:
            IN["snap"] = False
    t2._coll = _coll
    # first-prefill stand-in: the real _start on a non-main thread
    th = threading.Thread(target=bwa_tp2._start, name="prefill_worker"); th.start(); th.join()
    stop = threading.Event()

    def fake_ctrl():   # rank 0 only (asserted below): random rung requests, in bursts
        rc = random.Random(seed * 7 + 3)
        L = len(bwa_tp2.LADDER)
        while not stop.is_set():
            r = rc.random()
            if r < 0.3:
                for _ in range(rc.randint(2, 4)):   # burst: several changes within one iteration
                    bwa_tp2._request(rc.randrange(L))
            elif r < 0.5:
                t_end = time.perf_counter() + 0.002   # busy writes for 2 ms -> lands inside snap
                while time.perf_counter() < t_end:
                    bwa_tp2._request(rc.randrange(L))
            else:
                bwa_tp2._request(rc.randrange(L))
            time.sleep(rc.uniform(0.0, 0.004))
    if rank == 0 and bwa_tp2._B["role"] == "controller":
        threading.Thread(target=fake_ctrl, name="fake_ctrl", daemon=True).start()
    COND = compile(cond_txt, "<ph41tb yield condition>", "eval")
    rs = random.Random(seed)                 # shared: job starts / durations (identical on both ranks)
    rl = random.Random(seed * 1000 + rank)   # rank-local: flag timing jitter, snap -> decision jitter
    kst = {"since": 0, "yields": 0}
    self = Sched()
    job = None; seq = []; merges = 0; jobs = 0
    for it in range(n_it):
        IN["it"] = it
        t2.snap(job, None, lambda: 0)
        # merge on the agreed snapshot (ph41tb S10), new prefill on shared state
        if job is not None and t2.sg("jm", job):
            job = None; merges += 1
        if job is None and rs.random() < 0.08:
            now = time.perf_counter(); dur = rs.uniform(0.0003, 0.006)
            td = now + dur + rl.uniform(0.0, 0.0008)          # rank-specific completion time
            job = {"done": TFlag(td), "ev": TFlag(td + rl.uniform(0.0, 0.0004))}
            jobs += 1
        time.sleep(rl.uniform(0.0, 0.0003))   # rank-specific delay between the loop top and the decision
        env = {"_VP_YK": g41["_VP_YK"], "kst": kst, "pf_pw": 0.0, "pw": {"w": 0.0}, "pf_pause": False, "job": job, "_t2": t2,
               "self": self, "pf_trig": 0}
        y = bool(eval(COND, env))
        if y:
            kst["since"] = 0; kst["yields"] += 1
        else:
            kst["since"] = kst["since"] + 1 if job is not None else 0
        seq.append((t2.RG["applied"], g41["_VP_YK"][0], y))
    stop.set()
    time.sleep(0.01)
    names = sorted(t.name for t in threading.enumerate())
    multi = sum(1 for v in W["per_it"].values() if v >= 2)
    q.put(dict(rank=rank, seq=seq, role=bwa_tp2._B["role"], threads=names, writes=W["n"], in_snap=W["in_snap"], multi=multi,
               n_req=bwa_tp2._B["n_req"], applies=t2.RG["n_apply"], merges=merges, jobs=jobs, yields=kst["yields"],
               calls=t2.ST["calls"], ctrl=bwa_tp2._B["ctrl"] is not None))
    dist.destroy_process_group()


def tp1_main(q, tmpd):
    """tp 1 (no CPU group): pyhook45 behaviour -- the controller side applies directly, snap agrees nothing."""
    os.environ.update(VP_BWA="1", VP_BWA_REVERSE="1", VP_BWA_W="M2b", VP_BWA_FIXED="Y2", VP_BWA_CTRL_DIR=os.path.abspath(PD),
                      TMPDIR=tmpd)
    sys.path.insert(0, HERE)
    import tp2_route as t2
    import bwa_tp2
    t2.ST.update(tp=1, rank=0, cpu=None)
    g41 = {"_VP_YK": [0, 0.0, None, None]}
    bwa_tp2.install(g41, finder=False)
    bwa_tp2._B["pacer"] = Pacer()
    th = threading.Thread(target=bwa_tp2._start, name="prefill_worker"); th.start(); th.join()
    r = {"after_start": (g41["_VP_YK"][0], bwa_tp2._B["rung"], bwa_tp2._B["role"])}
    th = threading.Thread(target=bwa_tp2._request, args=(bwa_tp2.LADDER.index("pm70"),)); th.start(); th.join()
    r["after_req_pm70"] = (g41["_VP_YK"][0], bwa_tp2._B["rung"], bwa_tp2._B["pacer"].get(0))
    th = threading.Thread(target=bwa_tp2._request, args=(bwa_tp2.LADDER.index("Y1"),)); th.start(); th.join()
    r["after_req_Y1"] = (g41["_VP_YK"][0], bwa_tp2._B["rung"], bwa_tp2._B["pacer"].get(0))
    t2.snap(None, None, lambda: 0)
    r.update(after_snap=(g41["_VP_YK"][0], bwa_tp2._B["rung"]), n_apply=t2.RG["n_apply"], calls=t2.ST["calls"],
             n_req=bwa_tp2._B["n_req"], agreeing=t2.agreeing(), L=bwa_tp2.LADDER)
    q.put(r)


def tp1_check():
    import multiprocessing as mp
    import shutil
    ctx = mp.get_context("spawn"); q = ctx.Queue(); tmpd = tempfile.mkdtemp(prefix="simrung_")
    p = ctx.Process(target=tp1_main, args=(q, tmpd)); p.start()
    try:
        r = q.get(timeout=120)
    except Exception:
        r = None
    p.join(10)
    if p.is_alive():
        p.kill()
    shutil.rmtree(tmpd, ignore_errors=True)
    check(r is not None, "TP1: finished")
    if r is None:
        return
    L = r["L"]
    check(r["after_start"] == (2, L.index("Y2"), "controller"), f"TP1: _start applies VP_BWA_FIXED=Y2 directly (k, rung, role) {r['after_start']}")
    check(r["after_req_pm70"] == (0, L.index("pm70"), round((1 / 0.70 - 1) * 65536)), f"TP1: request pm70 from a thread applied at once {r['after_req_pm70']}")
    check(r["after_req_Y1"] == (1, L.index("Y1"), 0), f"TP1: request Y1 from a thread applied at once {r['after_req_Y1']}")
    check(r["after_snap"] == (1, L.index("Y1")) and r["n_apply"] == 0 and r["calls"] == 0 and r["n_req"] == 0 and not r["agreeing"],
          f"TP1: no agreement path used (snap collectives {r['calls']}, agreed applies {r['n_apply']}, slot requests {r['n_req']})")


def free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close()
    return p


def run(n_it, seed, cond_txt, label, port):
    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    tmpd = tempfile.mkdtemp(prefix="simrung_")
    ps_ = [ctx.Process(target=rank_main, args=(r, port, n_it, seed, cond_txt, q, tmpd)) for r in (0, 1)]
    for p in ps_:
        p.start()
    got = []; t0 = time.time()
    while len(got) < 2 and time.time() - t0 < 600:
        try:
            got.append(q.get(timeout=5))
        except Exception:
            if not any(p.is_alive() for p in ps_):
                break
    for p in ps_:
        p.join(10)
        if p.is_alive():
            p.kill()
    import shutil
    shutil.rmtree(tmpd, ignore_errors=True)
    check(len(got) == 2, f"{label}: both ranks finished (no hang)")
    got.sort(key=lambda d: d["rank"])
    return got


if __name__ == "__main__":
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    cond = extract_cond()
    print("yield condition extracted from ph41tb.py:\n    if " + cond.replace("\n", "\n    ") + ":", flush=True)
    tp1_check()
    # positive run: the generated condition (agreed snapshot read)
    g = run(N, 1, cond, "POS", free_port())
    if len(g) == 2:
        r0, r1 = g
        same = r0["seq"] == r1["seq"]
        first = next((i for i, (a, b) in enumerate(zip(r0["seq"], r1["seq"])) if a != b), None)
        check(len(r0["seq"]) == len(r1["seq"]) == N, f"POS: {N} iterations recorded on both ranks")
        check(same, f"POS: identical (agreed rung, applied yield k, yield decision) sequences" + ("" if same else f" -- first mismatch at {first}: {r0['seq'][first]} vs {r1['seq'][first]}"))
        check(r0["calls"] == r1["calls"] == N, f"POS: one collective per iteration on both ranks ({r0['calls']}, {r1['calls']})")
        check(r0["role"] == "controller" and r0["ctrl"] and "vp_bwa" in r0["threads"], f"POS: rank 0 has the controller (threads {r0['threads']})")
        check(r1["role"] == "follower" and not r1["ctrl"] and "vp_bwa" not in r1["threads"] and "fake_ctrl" not in r1["threads"]
              and r1["writes"] == 0 and r1["n_req"] == 0, f"POS: rank 1 never ran a controller (role {r1['role']}, threads {r1['threads']}, slot writes {r1['writes']})")
        nchg = sum(1 for a, b in zip(r0["seq"], r0["seq"][1:]) if a[0] != b[0])
        ks = sorted({x[1] for x in r0["seq"]})
        ny = sum(1 for x in r0["seq"] if x[2])
        check(nchg >= 100 and ks == [0, 1, 2, 4], f"POS: agreed rung changed {nchg} times (applies {r0['applies']}/{r1['applies']}), yield k values {ks}")
        check(r0["in_snap"] > 0 and r0["multi"] > 0, f"POS: rank 0 slot writes {r0['writes']}, {r0['in_snap']} while inside snap's collective, "
              f"{r0['multi']} iterations with >= 2 writes")
        check(0 < ny < N, f"POS: yields {ny} of {N} iterations; jobs {r0['jobs']}, agreed merges {r0['merges']}")
    # negative control: the condition reading the LIVE local flags (pyhook46 ph41t's text)
    neg = cond.replace(AGREED, LIVE)
    g = run(N, 1, neg, "NEG", free_port())
    if len(g) == 2:
        r0, r1 = g
        mm = sum(1 for a, b in zip(r0["seq"], r1["seq"]) if a != b)
        mmy = sum(1 for a, b in zip(r0["seq"], r1["seq"]) if a[2] != b[2])
        check(mm >= 1, f"NEG (live flags): {mm} mismatching iterations ({mmy} with different yield decisions) -> the sim detects divergence")
    print("SIM_RUNG", "FAIL" if FAIL else "PASS", FAIL, flush=True)
    sys.exit(1 if FAIL else 0)
