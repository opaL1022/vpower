"""GSM8K accuracy probe for a running SGLang server (P2 gate 3 v2, pd/MULTIGPU_P2_DESIGN.md section 16).

usage: python3 gsm8k_eval.py <port> <gsm8k test.jsonl> <out.json> [n=200] [concurrency=32]
The first n questions of the official test split (openai/grade-school-math test.jsonl), identical for every arm; zero-shot chat
prompt, greedy (temperature 0), max 1024 new tokens; `concurrency` requests in flight (a new one starts when one finishes), so
prefills overlap running decodes as in serving. Answer = the number after the last '####' in the output, else the last number;
gold = the number after '####' in the reference. Writes per-question correctness and texts plus the accuracy.
"""
import json
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

port, path, out = int(sys.argv[1]), sys.argv[2], sys.argv[3]
n = int(sys.argv[4]) if len(sys.argv) > 4 else 200
conc = int(sys.argv[5]) if len(sys.argv) > 5 else 32
rows = [json.loads(l) for l in open(path) if l.strip()][:n]
try:   # the served model name (SGLang /v1/models); "default" if unavailable
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=30) as _r:
        MODEL = json.loads(_r.read())["data"][0]["id"]
except Exception:   # noqa: BLE001
    MODEL = "default"
NUM = re.compile(r"-?\d[\d,]*\.?\d*")


def num(s):
    if s is None:
        return None
    s = s.replace(",", "").strip().rstrip(".")
    try:
        v = float(s)
    except ValueError:
        return None
    return v


def extract(text):
    if "####" in text:
        m = NUM.findall(text.rsplit("####", 1)[1])
        if m:
            return num(m[0])
    m = NUM.findall(text)
    return num(m[-1]) if m else None


def ask(i):
    q = rows[i]["question"]
    body = {"model": MODEL, "temperature": 0, "max_tokens": 1024,
            "messages": [{"role": "user", "content": "Solve the following math problem step by step. "
                          "Write the final numeric answer on the last line after '####'.\n\n" + q}]}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                d = json.loads(r.read())
            return i, d["choices"][0]["message"]["content"], d["choices"][0].get("finish_reason")
        except Exception as e:   # noqa: BLE001
            err = repr(e)
            time.sleep(2)
    return i, None, "error: " + err


t0 = time.time()
with ThreadPoolExecutor(conc) as ex:
    res = sorted(ex.map(ask, range(len(rows))))
texts = [r[1] for r in res]
gold = [num(rows[i]["answer"].rsplit("####", 1)[1]) for i in range(len(rows))]
pred = [extract(t) if t is not None else None for t in texts]
ok = [p is not None and g is not None and abs(p - g) < 1e-6 for p, g in zip(pred, gold)]
errs = sum(1 for t in texts if t is None)
d = {"n": len(rows), "correct": ok, "accuracy": sum(ok) / len(rows), "errors": errs,
     "finish": [r[2] for r in res], "texts": texts, "pred": pred, "gold": gold, "concurrency": conc,
     "elapsed_s": time.time() - t0, "model": MODEL}
json.dump(d, open(out, "w"))
print(f"gsm8k n {len(rows)} accuracy {d['accuracy']:.4f} errors {errs} truncated "
      f"{sum(1 for r in res if r[2] == 'length')} elapsed {d['elapsed_s']:.0f} s")
