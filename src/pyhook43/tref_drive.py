"""Traffic for the reference-table job (jobs/yk25.job.sh): real-text prompts, phases timed with time.perf_counter()
(CLOCK_MONOTONIC, same clock as the server's step log). Writes phases.json.
  P: solo prefills (max_new_tokens=1 -> no decode): 256..4000 tokens x2 sequential, then 2x / 4x 4000 concurrent
  D: solo decode sweep: N concurrent requests (2048-token prompts, 300 output tokens, ignore_eos) for N in NS
  M     : mixed, smoke-like: 45 long decodes (2048 in, 600 out) + a 2048-token prefill every 120 ms for 8 s
usage: tref_drive.py <port> <model_dir> <text_json> <out_phases_json> [P2]
"""
import json
import sys
import threading
import time
import urllib.request

port, model, text_json, out = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
from transformers import AutoTokenizer   # noqa: E402

tok = AutoTokenizer.from_pretrained(model)
txt = " ".join(c["value"] for d in json.load(open(text_json))[:400] for c in d["conversations"])
ids = tok(txt)["input_ids"]
print("text tokens", len(ids), flush=True)
cur = [0]


def take(n):
    i = cur[0]
    if i + n > len(ids):
        i = 0
    cur[0] = i + n
    return ids[i:i + n]


def gen(n_in, n_out):
    body = json.dumps({"input_ids": take(n_in), "sampling_params": {"max_new_tokens": n_out, "temperature": 0,
                                                                     "ignore_eos": True}}).encode()
    rq = urllib.request.Request(f"http://127.0.0.1:{port}/generate", body, {"Content-Type": "application/json"})
    try:
        urllib.request.urlopen(rq, timeout=300).read()
    except Exception as e:
        print("req", n_in, n_out, repr(e)[:160], flush=True)


def par(jobs):
    th = [threading.Thread(target=gen, args=a) for a in jobs]
    [t.start() for t in th]
    [t.join() for t in th]


for _ in range(300):
    try:
        urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2)
        break
    except Exception:
        time.sleep(1)
print("healthy", time.strftime("%T"), flush=True)
gen(512, 4)   # warm-up (starts the controller thread)
time.sleep(1.0)
ph = []
if len(sys.argv) > 5 and sys.argv[5] == "P4":
    # 972203: concurrent bursts ran as 1 + (k-1) (the first request is admitted alone). Here a 4000-token blocker prefill is
    # sent first and the k x 2046 burst 15 ms later, while the blocker runs, so the k requests queue and are batched together.
    t0 = time.perf_counter()
    for _ in range(4):
        for k in (8, 7, 6):
            b = threading.Thread(target=gen, args=(4000, 1)); b.start(); time.sleep(0.015)
            par([(2046, 1)] * k); b.join(); time.sleep(0.1)
    ph.append(dict(name="P", t0=t0, t1=time.perf_counter()))
    ph.append(dict(name="D", t0=-2.0, t1=-1.0))
    json.dump(ph, open(out, "w"))
    print("requests done", time.strftime("%T"), flush=True)
    sys.exit(0)
if len(sys.argv) > 5 and sys.argv[5] == "P3":
    # 972191: 8 x 2048 = 16384 was split by the scheduler (14336 + 2048); the smoke ran 8 x 2046..2047 in one call.
    # k x 2046 for k = 6, 7, 8 (12276 / 14322 / 16368), 4 repetitions each
    t0 = time.perf_counter()
    for _ in range(4):
        for k in (6, 7, 8):
            par([(2046, 1)] * k); time.sleep(0.1)
    ph.append(dict(name="P", t0=t0, t1=time.perf_counter()))
    ph.append(dict(name="D", t0=-2.0, t1=-1.0))
    json.dump(ph, open(out, "w"))
    print("requests done", time.strftime("%T"), flush=True)
    sys.exit(0)
if len(sys.argv) > 5 and sys.argv[5] == "P2":
    # 12-05 extension (after 972150: 52.6% of the smoke's prefill GPU time was in batched prefills > 4000 tokens): solo batched
    # prefills, k x 2048 (k = 2..8 -> 4096..16384) and k x 4000 (k = 2..4), 3 repetitions each, plus 3072 / 4000 singles as overlap
    t0 = time.perf_counter()
    for _ in range(3):
        gen(3072, 1); gen(4000, 1)
        for k in range(2, 9):
            par([(2048, 1)] * k); time.sleep(0.1)
        for k in range(2, 5):
            par([(4000, 1)] * k); time.sleep(0.1)
    ph.append(dict(name="P", t0=t0, t1=time.perf_counter()))
    ph.append(dict(name="D", t0=-2.0, t1=-1.0))
    json.dump(ph, open(out, "w"))
    print("requests done", time.strftime("%T"), flush=True)
    sys.exit(0)
# 972131: with 48 output tokens the early requests finished before the last ones were admitted, so steady bs = N never
# happened above bs 15. Now 300 output tokens (~150 steady steps even at N = 128) and one pass; build / hold-out split by window.
NS = [1, 4, 8, 16, 32, 48, 64, 96, 128]
t0 = time.perf_counter()
for n in (256, 512, 1024, 2048, 3072, 4000):
    for _ in range(2):
        gen(n, 1)
par([(4000, 1)] * 2)
par([(4000, 1)] * 4)
ph.append(dict(name="P", t0=t0, t1=time.perf_counter())); time.sleep(0.3)
t0 = time.perf_counter()
for n in NS:
    par([(2048, 300)] * n)
    time.sleep(0.2)
ph.append(dict(name="D", t0=t0, t1=time.perf_counter())); time.sleep(0.3)
print("solo phases done", time.strftime("%T"), flush=True)
t0 = time.perf_counter()
th = [threading.Thread(target=gen, args=(2048, 600)) for _ in range(45)]
[t.start() for t in th]
time.sleep(2.0)
tm0 = time.perf_counter(); pre = []
while time.perf_counter() - tm0 < 8.0:
    t = threading.Thread(target=gen, args=(2048, 1)); t.start(); pre.append(t)
    time.sleep(0.12)
tm1 = time.perf_counter()
[t.join() for t in pre]
[t.join() for t in th]
ph.append(dict(name="M", t0=t0, t1=time.perf_counter(), mix0=tm0, mix1=tm1))
json.dump(ph, open(out, "w"))
print("requests done", time.strftime("%T"), flush=True)
