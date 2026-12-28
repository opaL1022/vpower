"""stepcopy_load.py -- fixed-length random-token load for stepcopy.job.sh (sglang.bench_serving does not import in the venv used: datasets / pyarrow mismatch).
usage: python3 stepcopy_load.py PORT INPUT_LEN OUTPUT_LEN REQUESTS RATE(req/s, or inf) OUT.json     Poisson arrivals, streaming, ignore_eos"""
import asyncio, json, random, statistics as st, sys, time
import aiohttp
port, il, ol, n, rate, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5]), sys.argv[6]
rng = random.Random(11 + il)
async def one(s, ids, R):
    t0 = time.perf_counter(); T = []; k = 0
    try:
        async with s.post(f"http://127.0.0.1:{port}/generate", json=dict(input_ids=ids, stream=True, sampling_params=dict(temperature=0, max_new_tokens=ol, ignore_eos=True))) as r:
            r.raise_for_status()
            async for line in r.content:
                if line.startswith(b"data:") and b"[DONE]" not in line:
                    d = json.loads(line[5:]); c = d.get("meta_info", {}).get("completion_tokens", 0)
                    if c > k: T.append((time.perf_counter() - t0, c)); k = c
        R.append(dict(ok=k == ol, tokens=k, ttft=T[0][0], tpot=(T[-1][0] - T[0][0]) / max(1, T[-1][1] - T[0][1])))
    except Exception as ex: R.append(dict(ok=False, err=repr(ex)[:200], tokens=k))
async def main():
    R, J = [], []; t0 = time.perf_counter()
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0), timeout=aiohttp.ClientTimeout(total=180), read_bufsize=1 << 22) as s:
        for _ in range(n):
            J.append(asyncio.create_task(one(s, [rng.randrange(1000, 140000) for _ in range(il)], R)))
            if rate != float("inf"): await asyncio.sleep(rng.expovariate(rate))
        await asyncio.gather(*J)
    ok = [x for x in R if x["ok"]]; json.dump(dict(args=sys.argv[1:-1], secs=time.perf_counter() - t0, results=R), open(out, "w"))
    m = lambda k: f"{1e3 * st.median(x[k] for x in ok):.1f}" if ok else "-"
    print(f"ok {len(ok)}/{n} in {time.perf_counter() - t0:.1f} s, median TTFT {m('ttft')} ms, TPOT {m('tpot')} ms; first error {next((x.get('err', x['tokens']) for x in R if not x['ok']), None)}"); return 0 if len(ok) == n else 1
sys.exit(asyncio.run(main()))
