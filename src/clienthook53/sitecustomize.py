# clienthook53 (pd/MULTIGPU_4GPU_COMPARE.md, phase-shift trace): client-side hooks for sglang.bench_serving, all env-gated
# (no env set => no change). Superset of src/clienthook (VP_GAMMA_SHAPE kept byte-for-byte in behaviour).
#   VP_NO_SHUFFLE=1        random.shuffle becomes a no-op in the client process, so the sharegpt loader keeps the file order
#                          (benchmark/datasets/sharegpt.py shuffles before sampling; nothing else on the sharegpt path uses it).
#   VP_RATE_SCHEDULE=<json> [[count, rate], ...]: piecewise-constant Poisson arrivals by request index. bench_serving's
#                          get_request draws one np.random.exponential(1/rate) gap AFTER yielding request j, i.e. before request
#                          j+1; call j therefore returns exponential(1 / rate of the segment that holds request j+1). The
#                          --request-rate argument only labels the run. Seeded by bench_serving's np.random.seed(--seed).
#   VP_GAMMA_SHAPE=k       as src/clienthook (gamma(k) gaps, same mean). Not combinable with VP_RATE_SCHEDULE.
import os, sys
if os.environ.get("VP_NO_SHUFFLE") == "1":
    import random as _random
    _random.shuffle = lambda x, *a, **k: None
    print("[clienthook53] random.shuffle -> no-op (file order kept)", file=sys.stderr, flush=True)
if os.environ.get("VP_RATE_SCHEDULE"):
    if os.environ.get("VP_GAMMA_SHAPE"):
        raise SystemExit("[clienthook53] VP_RATE_SCHEDULE and VP_GAMMA_SHAPE are exclusive")
    import json as _json
    import numpy as _np
    _seg = _json.load(open(os.environ["VP_RATE_SCHEDULE"]))
    _bounds, _rates, _c = [], [], 0
    for _n, _r in _seg:
        _c += int(_n); _bounds.append(_c); _rates.append(float(_r))
    _orig = _np.random.exponential
    _st = {"j": 0}

    def exponential(scale=1.0, size=None):
        nxt = _st["j"] + 1   # index of the request this gap precedes
        _st["j"] += 1
        i = 0
        while i < len(_bounds) - 1 and nxt >= _bounds[i]:
            i += 1
        return _orig(1.0 / _rates[i], size)
    _np.random.exponential = exponential
    print(f"[clienthook53] rate schedule {len(_seg)} segments, {_c} requests: {[(int(n), r) for n, r in _seg]}", file=sys.stderr, flush=True)
elif os.environ.get("VP_GAMMA_SHAPE"):
    import numpy as _np
    _k = float(os.environ["VP_GAMMA_SHAPE"])

    def exponential(scale=1.0, size=None):
        return _np.random.gamma(_k, scale / _k, size)
    _np.random.exponential = exponential
    print(f"[clienthook53] np.random.exponential -> gamma(shape {_k}) (CV {_k ** -0.5:.2f})", file=sys.stderr, flush=True)
