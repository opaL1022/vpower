"""probe.py <work dir> "<rates>": demo streaming probe. At every rate phase, once both arms have passed the
VP_BARRIER point, wait SETTLE s, then send the same chat request (temperature 0) to both servers at the same
instant and append the streamed text to <work>/stream_<arm>.log as it arrives."""
import json, os, sys, threading, time, urllib.request
W, RATES = sys.argv[1], sys.argv[2].split()
B = os.environ["VP_BARRIER"]; SETTLE = float(os.environ.get("PROBE_SETTLE", "25"))
PORTS = {"B0": 31000, "L4S": 31100}
PROMPT = "請用繁體中文寫三段話，說明大型語言模型推論時 prefill 和 decode 這兩個階段有什麼不同，各自比較吃 GPU 的哪一種資源。"
logs = {a: open(f"{W}/stream_{a}.log", "a", buffering=1) for a in PORTS}

def model_id(port):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=10) as r:
        return json.load(r)["data"][0]["id"]

def stream(arm, tag, go):
    f, port = logs[arm], PORTS[arm]
    body = json.dumps({"model": model_id(port), "messages": [{"role": "user", "content": PROMPT}],
                       "max_tokens": 320, "temperature": 0, "stream": True}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", body, {"Content-Type": "application/json"})
    go.wait()
    f.write(f"\n── {tag} req/s 負載下送出 ──\n")
    t0 = time.time(); first = None; n = 0
    with urllib.request.urlopen(req, timeout=300) as r:
        for line in r:
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                continue
            d = json.loads(line[6:])["choices"][0]["delta"].get("content") or ""
            if d:
                first = first or time.time(); n += 1
                f.write(d); f.flush()
    f.write(f"\n── 完成：{time.time() - t0:.1f} 秒（第一個字 {first - t0:.2f} 秒）──\n")

for r in RATES:
    tag = f"r{r}"
    while sum(1 for x in os.listdir(B) if x.endswith("." + tag)) < 2:
        time.sleep(0.5)
    time.sleep(SETTLE)
    go = threading.Event()
    th = [threading.Thread(target=stream, args=(a, r, go)) for a in PORTS]
    for t in th: t.start()
    time.sleep(0.5); go.set()
    for t in th: t.join()
