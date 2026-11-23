#!/usr/bin/env python3
"""Tiny streaming load generator for llama-server (OpenAI-compatible /v1/completions, stream=True).

Poisson arrivals at --rate req/s, --n requests, prompt of --plen random words, --max_tokens output. Records per
request TTFT and the inter-token gaps; prints p50/p90/p99 of TTFT and ITL plus output token throughput, and can dump
all samples to --out (JSON) for distribution comparisons (real lowered clock vs virtual DVFS).
"""
import argparse, json, random, statistics, threading, time, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://127.0.0.1:8090/v1/completions")
ap.add_argument("--rate", type=float, default=2.0)
ap.add_argument("--n", type=int, default=60)
ap.add_argument("--plen", type=int, default=600)
ap.add_argument("--max_tokens", type=int, default=128)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--out", default="")
a = ap.parse_args()

rng = random.Random(a.seed)
words = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau".split()
res, lock = [], threading.Lock()


def one(i):
    prompt = " ".join(rng.choice(words) for _ in range(a.plen))
    body = json.dumps({"prompt": prompt, "max_tokens": a.max_tokens, "temperature": 0, "stream": True,
                       "ignore_eos": True, "cache_prompt": False}).encode()
    req = urllib.request.Request(a.url, data=body, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    ts = []
    with urllib.request.urlopen(req, timeout=600) as r:
        for line in r:
            line = line.strip()
            if line.startswith(b"data:") and b"[DONE]" not in line:
                ts.append(time.perf_counter())
    with lock:
        res.append({"ttft": (ts[0] - t0) if ts else None, "itl": [b - c for c, b in zip(ts, ts[1:])], "ntok": len(ts),
                    "e2e": (ts[-1] - t0) if ts else None})


threads, t_start = [], time.perf_counter()
for i in range(a.n):
    th = threading.Thread(target=one, args=(i,)); th.start(); threads.append(th)
    time.sleep(rng.expovariate(a.rate))
for th in threads:
    th.join()
wall = time.perf_counter() - t_start
ttft = sorted(x["ttft"] for x in res if x["ttft"] is not None)
itl = sorted(g for x in res for g in x["itl"])
q = lambda v, p: v[min(len(v) - 1, int(len(v) * p))] * 1e3 if v else float("nan")
ntok = sum(x["ntok"] for x in res)
print(f"n={len(res)} tok/s={ntok / wall:.1f} TTFT p50={q(ttft, .5):.1f} p90={q(ttft, .9):.1f} p99={q(ttft, .99):.1f} ms | "
      f"ITL p50={q(itl, .5):.2f} p90={q(itl, .9):.2f} p99={q(itl, .99):.2f} ms")
if a.out:
    json.dump(res, open(a.out, "w"))
