# clienthook: bursty arrivals for sglang.bench_serving (this SGLang has no --burstiness). With VP_GAMMA_SHAPE=k set,
# numpy.random.exponential(scale) returns gamma(k, scale/k): same mean inter-arrival time (1/rate), coefficient of
# variation 1/sqrt(k) (k = 0.0625 -> CV 4). bench_serving draws Poisson inter-arrival gaps with np.random.exponential
# (benchmark/serving.py get_request), and nothing else in the sharegpt path uses it.
import os, sys
if os.environ.get("VP_GAMMA_SHAPE"):
    import numpy as _np
    _k = float(os.environ["VP_GAMMA_SHAPE"])
    _orig = _np.random.exponential

    def exponential(scale=1.0, size=None):
        return _np.random.gamma(_k, scale / _k, size)
    _np.random.exponential = exponential
    print(f"[clienthook] np.random.exponential -> gamma(shape {_k}) (CV {_k ** -0.5:.2f})", file=sys.stderr, flush=True)
