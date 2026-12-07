"""P2 sections 46.1 / 47: relative layer pacing under TP2 barriers (offline model, 0 SU).

Per layer and rank: host lag (GPU idles until the host enqueues; exponential, mean HJ ms) -> pace sleep f * W -> attention work
-> all-reduce barrier 1 -> MoE work -> all-reduce barrier 2. f = 1/duty - 1. Work per layer 0.43 ms (2048-token prefill, M7),
split 0.4 / 0.6, +-2% jitter.
  mark "old"  (pyhook45 / 989646): W = GPU time since the previous layer's mark = everything, incl. the waits in both barriers.
  mark "own"  (section 47): W = own GPU time since the previous mark EXCLUDING the time spent in all-reduces (stop before each
              all-reduce, restart after it), i.e. host lag + attention + MoE work of this rank only.
Report: 2-rank / 1-rank prefill time per duty (median and max of 50 seeds). Pre-registered (section 47): "own" <= 1.1x for every
duty incl. 0.40; "old" diverges at 0.40 (negative control).
usage: python3 pace_tp2_sim.py
"""
import random


def run(duty, ranks, mark, L=48, w=0.43, hj=0.05, jit=0.02, seed=1):
    rnd = random.Random(seed)
    f = 1 / duty - 1
    t = [0.0] * ranks          # GPU clock per rank
    m = [None] * ranks         # old: last mark
    W = [None] * ranks         # own: accumulated own time since the last pace
    st = [0.0] * ranks         # own: start of the current own segment
    for _ in range(L):
        for r in range(ranks):
            t[r] += rnd.expovariate(1 / hj) if hj else 0.0
            if mark == "old":
                if m[r] is not None:
                    t[r] += f * (t[r] - m[r])
                m[r] = t[r]
            else:
                if W[r] is not None:
                    W[r] += t[r] - st[r]
                    t[r] += f * W[r]
                W[r] = 0.0; st[r] = t[r]
            t[r] += 0.4 * w * (1 + rnd.uniform(-jit, jit))
            if mark == "own":
                W[r] += t[r] - st[r]          # stop before the all-reduce
        b = max(t); t = [b] * ranks; st = [b] * ranks   # barrier 1 (restart after it)
        for r in range(ranks):
            t[r] += 0.6 * w * (1 + rnd.uniform(-jit, jit))
            if mark == "own":
                W[r] += t[r] - st[r]
        b = max(t); t = [b] * ranks; st = [b] * ranks   # barrier 2
    return max(t)


if __name__ == "__main__":
    ok = True
    for hj in (0.01, 0.05):
        for d in (1.0, .85, .70, .55, .40):
            row = []
            for mk in ("own", "old"):
                s1 = sorted(run(d, 1, mk, hj=hj, seed=k) for k in range(50))[25]
                s2 = sorted(run(d, 2, mk, hj=hj, seed=k) for k in range(50))
                rmed, rmax = s2[25] / s1, s2[-1] / s1
                row.append(f"{mk}: 1 rank {s1:6.1f} ms, 2/1 median {rmed:.3g} max {rmax:.3g}")
                if mk == "own" and rmax > 1.1:
                    ok = False
                if mk == "old" and d == .40 and rmed < 100:
                    ok = False
            print(f"lag {hj} duty {d:.2f} | " + " | ".join(row))
    print("PACE_SIM", "PASS" if ok else "FAIL", "(own <= 1.1x every duty, max over seeds; old diverges at 0.40)")
