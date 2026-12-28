"""fa3np_load.py -- blocks of open-loop load on ONE running server, switching the prefill FA3 arm between blocks (src/pyhook41n).
usage: python3 fa3np_load.py PORT CTL OUTDIR block NAME ARM SEED INPUT OUTPUT N RATE        one block
       python3 fa3np_load.py PORT CTL OUTDIR ab REPS INPUT OUTPUT N RATE STOP_EPOCH         REPS x the arms in FA3_ARMS (default S,B,N,M32), order rotated, same arrivals and prompts inside a rep
       python3 fa3np_load.py PORT CTL OUTDIR solo N INPUT OUTPUT                                one request at a time
Environment: FA3_REP0 = first rep (default 0), FA3_SEED0 = seed of rep 0 (default 100). Arm L4 = a server without the FA3 switch: the counters must stay 0.
A block: set the arm, send N requests (Poisson, random tokens, ignore_eos, streaming), wait for all of them. No block starts after STOP_EPOCH."""
import asyncio, json, mmap, os, random, statistics as st, sys, time
import aiohttp
port, ctlf, od = sys.argv[1:4]; ARMS = ["S", "B", "N", "M32", "Q", "W", "L4"]; AB = os.environ.get("FA3_ARMS", "S,B,N,M32").split(",")
fd = os.open(ctlf, os.O_RDWR); ctl = memoryview(mmap.mmap(fd, 32)).cast("i")
async def one(s, ids, ol, R, i):
    t0 = time.perf_counter(); T = []; k = 0; err = None
    try:
        async with s.post(f"http://127.0.0.1:{port}/generate", json=dict(input_ids=ids, stream=True, sampling_params=dict(temperature=0, max_new_tokens=ol, ignore_eos=True))) as r:
            r.raise_for_status()
            async for line in r.content:
                if line.startswith(b"data:") and b"[DONE]" not in line:
                    c = json.loads(line[5:]).get("meta_info", {}).get("completion_tokens", 0)
                    if c > k: T.append((round((time.perf_counter() - t0) * 1e3, 3), c)); k = c
    except Exception as ex: err = repr(ex)[:200]
    ok = k == ol and err is None; x = dict(i=i, ok=ok, tokens=k, err=err)
    if ok: x.update(ttft=T[0][0], tpot=(T[-1][0] - T[0][0]) / (T[-1][1] - T[0][1]), gaps=[round(b[0] - a[0], 2) for a, b in zip(T, T[1:])], step=max(b[1] - a[1] for a, b in zip(T, T[1:])))
    R.append(x)
async def block(name, arm, seed, il, ol, n, rate):
    rng = random.Random(seed); ids = [[rng.randrange(1000, 140000) for _ in range(il)] for _ in range(n)]; gap = [rng.expovariate(rate) if rate else 0 for _ in range(n)]
    a = ARMS.index(arm); ctl[0] = a; c0 = list(ctl[1:5]); R, J = [], []; t0 = time.perf_counter(); ep = time.time(); t = t0
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0), timeout=aiohttp.ClientTimeout(total=120), read_bufsize=1 << 22) as s:
        for i in range(n):
            J.append(asyncio.create_task(one(s, ids[i], ol, R, i))); t += gap[i]
            if rate: await asyncio.sleep(max(0, t - time.perf_counter()))
        await asyncio.gather(*J)
    d = [y - x for x, y in zip(c0, ctl[1:5])]; ok = [x for x in R if x["ok"]]; pure = sum(d) == 0 if arm == "L4" else (d[a] > 0 and sum(d) == d[a]) if a < 4 else (d[0] + d[2] > 0 and d[1] == d[3] == 0 and ctl[5] == 1)
    json.dump(dict(name=name, arm=arm, seed=seed, il=il, ol=ol, n=n, rate=rate, epoch=ep, mono=t0, secs=time.perf_counter() - t0, calls=d, pure=pure, results=R), open(f"{od}/{name}.json", "w"))
    m = lambda k: f"{st.median(x[k] for x in ok):.1f}" if ok else "-"
    print(f"   {time.strftime('%T')} {name:12s} {arm:4s} ok {len(ok)}/{n} {time.perf_counter() - t0:5.1f} s  TTFT p50 {m('ttft')}  TPOT p50 {m('tpot')} ms  prefill FA3 calls {d} {'' if pure else 'ARM NOT PURE'} {next((x['err'] for x in R if x['err']), '')}", flush=True)
async def ab(reps, il, ol, n, rate, stop):
    r0, s0 = int(os.environ.get("FA3_REP0", "0")), int(os.environ.get("FA3_SEED0", "100"))
    for r in range(r0, r0 + reps):
        for j in range(len(AB)):
            if time.time() > stop: print("   stop time reached", flush=True); return
            a = AB[(j + r) % len(AB)]; await block(f"r{r}_{a}", a, s0 + r, il, ol, n, rate); await asyncio.sleep(1)
async def solo(n, il, ol):
    rng = random.Random(7); R = []
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=60), read_bufsize=1 << 22) as s:
        for i in range(n): await one(s, [rng.randrange(1000, 140000) for _ in range(il)], ol, R, i)
    ok = [x for x in R if x["ok"]]; json.dump(R, open(f"{od}/solo.json", "w")); print(f"   solo ok {len(ok)}/{n}" + (f"  TTFT p50 {st.median(x['ttft'] for x in ok):.1f}  TPOT p50 {st.median(x['tpot'] for x in ok):.2f} ms" if ok else " " + str(R[0]["err"])), flush=True)
v = sys.argv[5:]
if sys.argv[4] == "block": asyncio.run(block(v[0], v[1], int(v[2]), int(v[3]), int(v[4]), int(v[5]), float(v[6])))
elif sys.argv[4] == "solo": asyncio.run(solo(int(v[0]), int(v[1]), int(v[2])))
else: asyncio.run(ab(int(v[0]), int(v[1]), int(v[2]), int(v[3]), float(v[4]), float(v[5])))
