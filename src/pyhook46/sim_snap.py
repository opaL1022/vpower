"""0-SU gate for the single-agreement version (pd/MULTIGPU_P2_DESIGN.md section 7 / 18): 2-process gloo simulation of the ph41t
loop structure using the REAL tp2_route.snap / sg / take_dfr. Each rank sees its own (rank-local, random) completion times for the
in-flight prefill's done flag, its GPU event and the mid-queue head, and its own deferred-free ready prefix. Pass: both ranks take
identical decision sequences (merge / pipe / mid pop / deferred-free counts), exactly ONE agreement call per iteration, no hang.
usage: python3 sim_snap.py   (exit 0 = pass); VP_SIM_LIVE=1 = negative control (live reads, must FAIL)
"""
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
FAIL = []


def check(c, msg):
    print(("PASS " if c else "FAIL ") + msg)
    if not c:
        FAIL.append(msg)


class Flag:
    def __init__(self, at, clock):
        self.at, self.clock = at, clock

    def is_set(self):
        return self.clock[0] >= self.at

    def query(self):
        return self.clock[0] >= self.at


def rank_main(rank, iters, seed, q):
    import torch.distributed as dist
    import tp2_route as t2
    dist.init_process_group("gloo", init_method="tcp://127.0.0.1:%d" % (29600 + seed % 1000), rank=rank, world_size=2)
    t2.ST.update(tp=2, rank=rank, cpu=dist.new_group(backend="gloo"))
    rng = random.Random(seed * 10 + rank)   # rank-local timing
    rs = random.Random(seed)                # shared: arrivals, deterministic state
    clock = [0]
    dec = []; job = None; mid_q = []; dq = []; jid = 0; calls0 = t2.ST["calls"]
    for it in range(iters):
        clock[0] = it

        def dfr_n():
            return next((i for i, x in enumerate(dq) if x > it), len(dq))   # entries ready at a rank-local time
        t2.snap(job, mid_q[0] if mid_q else None, dfr_n)
        if os.environ.get("VP_SIM_LIVE") == "1":   # negative control: read live (unagreed) values -> must diverge
            t2.SN["v"] = None
        n = t2.take_dfr(dfr_n)
        del dq[:n]
        dec.append(("free", it, n))
        dq.extend(it + rng.randint(0, 4) for _ in range(rs.randint(0, 2)))
        if job is None and rs.random() < 0.3:
            jid += 1
            d_at = it + rng.randint(1, 6)
            job = {"id": jid, "done": Flag(d_at, clock), "ev": Flag(d_at + rng.randint(0, 3), clock), "pipe": rs.random() < 0.3}
            if rs.random() < 0.02:
                job["err"] = RuntimeError("x")
            continue
        if job is not None and (t2.sg("jdn", job) and not job.get("mid") and job["pipe"] and t2.sg("jgpu", job)):
            job["mid"] = True; mid_q.append(job); dec.append(("pipe", it, job["id"])); job = None
            continue
        saved = "none"
        if mid_q:
            saved = job
            free = job is None or t2.sg("jd", job)
            job = mid_q.pop(0) if (t2.sg("mid", mid_q[0]) and free) else None
        if job is not None and t2.sg("jm", job):
            dec.append(("merge", it, job["id"], "err" in job))
            if not job.get("mid"):
                saved = "none" if saved == "none" else saved
            job = None
        if saved != "none":
            job = saved
    calls = t2.ST["calls"] - calls0
    h = t2.take_hist()
    us = sorted(x[0] for x in h)
    q.put((rank, dec, calls, us[len(us) // 2] if us else 0.0))
    dist.destroy_process_group()


def main():
    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    iters = 3000
    for seed in (1, 2, 3):
        q = ctx.Queue()
        ps_ = [ctx.Process(target=rank_main, args=(r, iters, seed, q)) for r in (0, 1)]
        for p in ps_:
            p.start()
        t0 = time.time(); got = []
        while len(got) < 2 and time.time() - t0 < 180:
            try:
                got.append(q.get(timeout=5))
            except Exception:
                pass
        for p in ps_:
            p.join(5)
            if p.is_alive():
                p.kill()
        check(len(got) == 2, f"seed {seed}: both ranks finished (no hang)")
        if len(got) == 2:
            got.sort()
            (_, d0, c0, p50), (_, d1, c1, _) = got
            nm = sum(1 for x in d0 if x[0] == "merge"); npipe = sum(1 for x in d0 if x[0] == "pipe")
            check(d0 == d1, f"seed {seed}: identical decision sequences ({len(d0)} entries, {nm} merges, {npipe} pipe hand-offs)")
            check(c0 == c1 == iters, f"seed {seed}: exactly one agreement per iteration ({c0} / {c1} calls, {iters} iterations)")
            print(f"INFO seed {seed}: agreement p50 {p50:.1f} us per iteration (this host's CPU)")
    print("SIMSNAP", "FAIL" if FAIL else "PASS", FAIL)
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
