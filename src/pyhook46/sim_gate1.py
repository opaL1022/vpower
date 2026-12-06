"""Gate 1 (0 SU, CPU only, pd/MULTIGPU_P2_DESIGN.md 3.1): offline checks of pyhook46's routing and agreement.
run: <sglang venv python> sim_gate1.py   (spawns 2 gloo processes; ~10 s; exit 0 = every check passed)
  A  real sglang parallel_state: a name-bound reference taken BEFORE the patch (like multiplexing_mixin / pyhook41's set_status)
     runs the new thread-local code; the module global _ENABLE_PDMUX_P_TP is never written; get_tp_group per thread.
  B  router: an object of GroupCoordinator's class whose attributes come from the P group in a thread with the flag set and
     from the D group otherwise (bound methods carry the real group); aliases replaced; isinstance holds.
  C  agreement under asynchronous local readiness: 2 ranks, each loop iteration mirrors the generated loop's call pattern
     (tick, agree_min for the deferred-free prefix, agree for pipe / mid / merge decisions reached only through agreed state);
     the "prefill done" flag of each rank flips at a different, random iteration. Checks: identical decision sequences, identical
     call counts, no hang (timeout), and the per-iteration agreement cost on this CPU (info only).
"""
import os
import random
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
FAIL = []


def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg, flush=True)
    if not cond:
        FAIL.append(msg)


def part_ab():
    import sglang.srt.distributed.parallel_state as ps
    from sglang.srt.distributed.parallel_state import set_pdmux_status as bound_set, get_tp_group as bound_get
    import tp2_route as t2
    t2.patch_parallel_state(ps)

    class G:   # stand-in groups (only attributes are read through the router)
        def __init__(self, name):
            self.unique_name = name; self.world_size = 2; self.rank_in_group = 0; self.cpu_group = None

        def all_reduce(self, x):
            return self.unique_name
    D, P = G("tp:0"), G("pdmux_prefill_tp:0")
    ps._TP = D; ps._PDMUX_PREFILL_TP_GROUP = P; ps._ATTN_TP = D; ps._MOE_TP = D; ps._MOE_EP = D
    out = {}

    def th(flag, key):
        bound_set(flag)
        out[key] = (bound_get().unique_name, ps.get_tp_group().unique_name)
    a = threading.Thread(target=th, args=(True, "p")); b = threading.Thread(target=th, args=(False, "d"))
    a.start(); a.join(); b.start(); b.join()
    check(out["p"] == ("pdmux_prefill_tp:0", "pdmux_prefill_tp:0"), f"A: P thread via name-bound refs -> {out['p']}")
    check(out["d"] == ("tp:0", "tp:0"), f"A: D thread via name-bound refs -> {out['d']}")
    check(ps._ENABLE_PDMUX_P_TP is False, "A: global _ENABLE_PDMUX_P_TP never written")
    t2.install_router()
    R = t2.ST["router"]
    check(R is not None and ps._TP is R and ps._ATTN_TP is R and ps._MOE_TP is R and ps._MOE_EP is R, "B: _TP and aliases -> router")
    check(isinstance(R, ps.GroupCoordinator), "B: isinstance(router, GroupCoordinator)")
    res = {}

    def th2(flag, key):
        bound_set(flag)
        g = ps.get_moe_tp_group()
        res[key] = (g.unique_name, g.all_reduce(None), bound_get() is R)
    a = threading.Thread(target=th2, args=(True, "p")); b = threading.Thread(target=th2, args=(False, "d"))
    a.start(); b.start(); a.join(); b.join()
    check(res["p"][:2] == ("pdmux_prefill_tp:0", "pdmux_prefill_tp:0") and res["p"][2], f"B: P thread MoE group -> {res['p']}")
    check(res["d"][:2] == ("tp:0", "tp:0") and res["d"][2], f"B: D thread MoE group -> {res['d']}")
    check(ps._ENABLE_PDMUX_P_TP is False, "B: global flag still False")


def rank_main(rank, iters, seed, q):
    import torch.distributed as dist
    import tp2_route as t2
    dist.init_process_group("gloo", init_method="tcp://127.0.0.1:%d" % (29500 + seed % 1000), rank=rank, world_size=2)
    t2.ST.update(tp=2, rank=rank, cpu=dist.new_group(backend="gloo"))
    rng = random.Random(seed * 10 + rank)   # rank-specific readiness timing
    rs = random.Random(seed)                # shared: what both ranks see identically (frees, new prefills)
    dec = []; job = None; mid_q = []; dq = []; jid = 0
    for it in range(iters):
        t2.tick()
        # deferred free: local ready-prefix differs per rank; release the agreed count
        dq.extend([it] * rs.randint(0, 2))
        ready = sum(1 for _ in dq[: rng.randint(0, len(dq))])
        n = t2.agree_min(ready)
        del dq[:n]
        if job is None and it % 7 == 0:
            jid += 1; job = {"id": jid, "done_at": it + rng.randint(1, 6), "mid": jid % 3 == 0}
        # pipe hand-off (reached only through agreed state: job is not None)
        if job is not None and t2.agree(it >= job["done_at"] and job["mid"]):
            mid_q.append(job); dec.append(("pipe", it, job["id"])); job = None; continue
        if mid_q:
            saved = job
            free = job is None or it >= job["done_at"]
            job = mid_q.pop(0) if t2.agree(rng.random() < 0.7 and free) else None
            if job is not None:
                dec.append(("mid", it, job["id"]))
            job = saved   # the mid job is consumed; back to the in-flight one
        if job is not None and t2.agree(it >= job["done_at"] + rng.randint(0, 2)):
            dec.append(("merge", it, job["id"], len(dq))); job = None
    h = t2.take_hist()
    us = sorted(x[0] for x in h)
    q.put((rank, dec, t2.ST["calls"], us[len(us) // 2] if us else 0.0, us[int(0.9 * len(us))] if us else 0.0,
           sum(x[1] for x in h) / max(1, len(h))))
    dist.destroy_process_group()


def part_c():
    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    for seed in (1, 2, 3):
        q = ctx.Queue()
        ps_ = [ctx.Process(target=rank_main, args=(r, 3000, seed, q)) for r in (0, 1)]
        for p in ps_:
            p.start()
        t0 = time.time(); got = []
        while len(got) < 2 and time.time() - t0 < 120:
            try:
                got.append(q.get(timeout=5))
            except Exception:
                pass
        for p in ps_:
            p.join(5)
            if p.is_alive():
                p.kill()
        check(len(got) == 2, f"C seed {seed}: both ranks finished (no hang)")
        if len(got) == 2:
            got.sort()
            (_, d0, c0, p50, p90, cpi), (_, d1, c1, _, _, _) = got
            check(d0 == d1, f"C seed {seed}: identical decision sequences ({len(d0)} decisions)")
            check(c0 == c1, f"C seed {seed}: identical agreement call counts ({c0})")
            print(f"INFO C seed {seed}: agreement cost per iteration p50 {p50:.1f} us p90 {p90:.1f} us, {cpi:.2f} calls/iter (CPU of this host)")


if __name__ == "__main__":
    part_ab()
    part_c()
    print("GATE1", "FAIL" if FAIL else "PASS", FAIL)
    sys.exit(1 if FAIL else 0)
