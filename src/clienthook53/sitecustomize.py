# clienthook53 (pd/MULTIGPU_4GPU_COMPARE.md, phase-shift trace): client-side hooks for sglang.bench_serving, all env-gated
# (no env set => no change). Superset of src/clienthook (VP_GAMMA_SHAPE kept byte-for-byte in behaviour).
#   VP_NO_SHUFFLE=1        random.shuffle becomes a no-op in the client process, so the sharegpt loader keeps the file order
#                          (benchmark/datasets/sharegpt.py shuffles before sampling; nothing else on the sharegpt path uses it).
#   VP_RATE_SCHEDULE=<json> [[count, rate], ...]: piecewise-constant Poisson arrivals by request index. bench_serving's
#                          get_request draws one np.random.exponential(1/rate) gap AFTER yielding request j, i.e. before request
#                          j+1; call j therefore returns exponential(1 / rate of the segment that holds request j+1). The
#                          --request-rate argument only labels the run. Seeded by bench_serving's np.random.seed(--seed).
#   VP_GAMMA_SHAPE=k       as src/clienthook (gamma(k) gaps, same mean). Not combinable with VP_RATE_SCHEDULE.
#   VP_ARRIVALS=<json> + VP_T0=<epoch s> (or VP_BARRIER_DIR + VP_NCLI + VP_CLIENT_I: t0 = last client's ready time + 1 s): replay absolute arrival times (multi-client split, pd/split_clients.py). The json is
#                          this client's list of offsets (s, from the common start VP_T0) in request order; sglang.benchmark.
#                          serving.get_request is replaced by a generator that sleeps until VP_T0 + offset[k] (wall clock, so
#                          N clients on one node share one time base) and yields request k. --request-rate only labels the run.
#                          VP_CLIENT_LOG=<json>: written at exit -- start (epoch at the generator's first call = the client's
#                          benchmark start), t0, n, lateness (send - target, s) p50 / p99 / max, late_start (first target already
#                          past when the generator started).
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

if os.environ.get("VP_ARRIVALS"):
    if os.environ.get("VP_RATE_SCHEDULE") or os.environ.get("VP_GAMMA_SHAPE"):
        raise SystemExit("[clienthook53] VP_ARRIVALS excludes VP_RATE_SCHEDULE / VP_GAMMA_SHAPE")
    import json as _json, time as _time, atexit as _atexit, importlib.abc as _iabc, importlib.machinery as _imach
    _arr = [float(x) for x in _json.load(open(os.environ["VP_ARRIVALS"]))]
    _T0 = float(os.environ.get("VP_T0", "nan"))
    _lst = {"start": None, "late": [], "late_start": None}

    async def _get_request(input_requests, request_rate, *a, **k):
        import asyncio
        global _T0
        _lst["start"] = _time.time()
        if len(input_requests) != len(_arr):
            raise SystemExit(f"[clienthook53] {len(input_requests)} requests loaded but {len(_arr)} arrival times")
        bd = os.environ.get("VP_BARRIER_DIR")
        if bd:   # start barrier: every client writes its ready time; t0 = latest ready time + 1 s, identical in all clients
            nc, ci = int(os.environ["VP_NCLI"]), int(os.environ["VP_CLIENT_I"])
            tmp = f"{bd}/c{ci}.ready.tmp"; open(tmp, "w").write(f"{_lst['start']:.6f}"); os.replace(tmp, f"{bd}/c{ci}.ready")
            dl = _time.time() + float(os.environ.get("VP_BARRIER_TO", "900"))
            while True:
                rs = [f"{bd}/c{i}.ready" for i in range(nc)]
                if all(os.path.exists(r) for r in rs):
                    _T0 = max(float(open(r).read()) for r in rs) + 1.0; break
                if _time.time() > dl:
                    raise SystemExit("[clienthook53] start barrier timed out")
                await asyncio.sleep(0.05)
            print(f"[clienthook53] barrier: {nc} clients ready, t0 {_T0:.3f} (this client waited {_T0 - _lst['start']:.1f} s)", file=sys.stderr, flush=True)
        _lst["late_start"] = _time.time() - (_T0 + _arr[0]) if _arr else 0.0
        for req, off in zip(input_requests, _arr):
            d = _T0 + off - _time.time()
            if d > 0:
                await asyncio.sleep(d)
            _lst["late"].append(_time.time() - (_T0 + off))
            yield req

    class _Fix(_iabc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name != "sglang.benchmark.serving":
                return None
            sys.meta_path.remove(self)
            spec = _imach.PathFinder.find_spec(name, path)
            sys.meta_path.insert(0, self)
            if spec is None:
                return None
            ex = spec.loader.exec_module

            def exec_module(m):
                ex(m)
                m.get_request = _get_request
                print(f"[clienthook53] get_request -> absolute arrivals ({len(_arr)} requests)", file=sys.stderr, flush=True)
            spec.loader.exec_module = exec_module
            return spec
    sys.meta_path.insert(0, _Fix())

    def _dump():
        p = os.environ.get("VP_CLIENT_LOG")
        if not p:
            return
        L = sorted(_lst["late"])
        q = lambda f: L[min(len(L) - 1, int(f * len(L)))] if L else None
        _json.dump({"start": _lst["start"], "t0": _T0, "n": len(_arr), "sent": len(L), "late_start": _lst["late_start"],
                    "late_p50": q(.5), "late_p99": q(.99), "late_max": L[-1] if L else None}, open(p, "w"))
    _atexit.register(_dump)
