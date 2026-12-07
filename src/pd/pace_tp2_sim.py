# per layer on each rank: [pace sleep f*(now - prev mark)] -> mark -> work w_r (jitter) -> all-reduce barrier (max over ranks)
import random
def run(duty, ranks, L=48, w=0.43, jit=0.02, seed=1):
    random.seed(seed); f = 1/duty - 1; t = [0.0]*ranks; mark = [None]*ranks
    for _ in range(L):
        for r in range(ranks):
            if mark[r] is not None: t[r] += f*(t[r]-mark[r])
            mark[r] = t[r]; t[r] += w*(1+random.uniform(-jit, jit))
        b = max(t); t = [b]*ranks
    return max(t)
for d in (1.0, .85, .70, .55, .40):
    s1 = run(d, 1); s2 = sorted(run(d, 2, seed=k) for k in range(50))
    print(f"duty {d:.2f}: 1 rank {s1:8.1f} ms  2 ranks median {s2[25]:.3g} ms  max {s2[-1]:.3g} ms  ratio {s2[25]/s1:.3g}")
