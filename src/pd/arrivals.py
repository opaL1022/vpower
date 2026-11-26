"""arrivals.py -- reconstruct bench_serving's Poisson send times without numpy.
sglang 0.5.19 benchmark/serving.py: np.random.seed(seed) once, then request 0 is sent at t=0 and request i+1 after
np.random.exponential(1/rate) (numpy's only use for sharegpt datasets; the dataset shuffle uses Python's random).
numpy legacy seeding of a scalar int = MT19937 init_genrand(seed); exponential = -log(1 - genrand_res53()) * scale.
Python's random module runs the same MT19937 and random() is genrand_res53, so we only build the state ourselves."""
import math, random

def _init_genrand(seed):
    mt = [0] * 624
    mt[0] = seed & 0xffffffff
    for i in range(1, 624):
        mt[i] = (1812433253 * (mt[i - 1] ^ (mt[i - 1] >> 30)) + i) & 0xffffffff
    return mt

def send_times(seed, rate, n):
    r = random.Random()
    r.setstate((3, tuple(_init_genrand(seed)) + (624,), None))
    t, out = 0.0, []
    for i in range(n):
        out.append(t)
        t += -math.log(1.0 - r.random()) / rate
    return out

def send_times_random_ids(seed, rate, n, vocab_size=151643, len_draws=0):
    """random-ids dataset: numpy draws vocab offsets first (legacy masked rejection on 32-bit words; the length
    randint(L, L+1) of range ratio 1.0 draws nothing), then the Poisson intervals."""
    r = random.Random()
    r.setstate((3, tuple(_init_genrand(seed)) + (624,), None))
    rng = vocab_size - 1
    mask = 1
    while mask < rng: mask = (mask << 1) | 1
    for _ in range(len_draws):
        r.getrandbits(32)
    for _ in range(n):
        while True:
            v = r.getrandbits(32) & mask
            if v <= rng: break
    t, out = 0.0, []
    for i in range(n):
        out.append(t)
        t += -math.log(1.0 - r.random()) / rate
    return out
