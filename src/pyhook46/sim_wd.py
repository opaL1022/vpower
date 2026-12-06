"""0-SU check of the v4 agreement wait decomposition (tp2_route.snap): 2 gloo processes, rank 1 sleeps D ms before every snap.
Expect rank 0 peer_late ~= D ms and last_arrival share ~0; rank 1 peer_late ~= 0 and last_arrival share ~1; post small on both.
usage: python3 sim_wd.py   (exit 0 = pass)"""
import multiprocessing as mp
import os
import sys
import time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
D = 0.002


def rank_main(rank, q):
    import torch.distributed as dist
    import tp2_route as t2
    dist.init_process_group("gloo", init_method="tcp://127.0.0.1:29711", rank=rank, world_size=2)
    t2.ST.update(tp=2, rank=rank, cpu=dist.new_group(backend="gloo"))
    for _ in range(200):
        if rank == 1:
            time.sleep(D)
        t2.snap(None, None, lambda: 0)
    w = t2.take_wd()[20:]
    n = len(w)
    pl = sorted(x[0] for x in w); po = sorted(x[1] for x in w)
    q.put((rank, pl[n // 2], po[n // 2], sum(x[2] for x in w) / n, t2.ST["calls"]))
    dist.destroy_process_group()


if __name__ == "__main__":
    ctx = mp.get_context("spawn"); q = ctx.Queue()
    ps = [ctx.Process(target=rank_main, args=(r, q)) for r in (0, 1)]
    [p.start() for p in ps]; R = sorted(q.get(timeout=120) for _ in ps); [p.join() for p in ps]
    ok = True
    for rank, pl, po, last, calls in R:
        print(f"rank {rank}: peer_late p50 {pl:.0f} us, post p50 {po:.0f} us, last-arrival share {last:.2f}, calls {calls}")
    (_, pl0, po0, l0, c0), (_, pl1, po1, l1, c1) = R
    ok &= 0.7 * D * 1e6 <= pl0 <= 1.5 * D * 1e6 and l0 < 0.1
    ok &= pl1 < 0.2 * D * 1e6 and l1 > 0.9 and c0 == c1 == 200
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)
