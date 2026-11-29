#!/usr/bin/env python3
"""pdbench.py -- open-loop / closed-loop streaming load generator for llama-server (/completion), stdlib only.

Writes RAW per-request JSONL (one line per request) + a header line; no summary statistics are computed here
(scoring is done afterwards by pdscore.py so the scoring rule can be re-applied to the raw data).

Prompt-cache avoidance: every prompt is a list of random token ids (drawn from a seeded RNG, so each request is
a different random sequence -> no shared prefixes beyond chance), sent with "cache_prompt": false; the servers
are also started with --cache-ram 0 (no host-side prompt cache).  Output length is forced: "n_predict"=L_out,
"ignore_eos": true, "stop": [] ; the raw record keeps tokens_predicted from the server to verify.

Workloads (--wl):
  fixed:IN:OUT       every request IN input tokens, OUT output tokens, e.g. fixed:2048:256 (a), fixed:512:512 (b)
  mix:S:L:P:OUT      (d) long/short mix: input L tokens with probability P, else S; OUT output tokens, e.g. mix:512:4096:0.2:256
  sharegpt           log-normal fit to the ShareGPT length statistics reported in Nexus (arXiv 2507.06608, Table 1:
                     input mean/P50/P95/P99 496/432/970/1367, output 97/37/383/474):
                       input  ~ LogNormal(mu=ln 432, sigma=0.525), clipped to [16, 2048]
                       output ~ LogNormal(mu=ln 37,  sigma=1.388), clipped to [4, 1024]
                     (fit: sigma from mean/median; check P95/P99 = 1023/1467 in, 362/933 out before clipping)
Request i always gets the same (prompt, L_in, L_out) for a given --seed and --wl, independent of rate/mode, so all
arms share one prompt set.  Arrival gaps are seeded unit exponentials scaled by 1/rate (same sequence for all
arms at the same rate; at different rates the same sequence is just scaled).

Modes:
  --mode open   --rate R --n N        Poisson arrivals
  --mode closed --conc C --n N        C workers, each sends its next request when the previous one finished
  --mode burst  --conc C              C requests sent at t=0 (decode-alone reference: measure ITL after all TTFTs)
"""
import argparse, json, math, os, random, socket, sys, threading, time

ap = argparse.ArgumentParser()
ap.add_argument("--host", default="127.0.0.1")
ap.add_argument("--port", type=int, default=8090)
ap.add_argument("--wl", required=True)
ap.add_argument("--mode", default="open", choices=["open", "closed", "burst"])
ap.add_argument("--rate", type=float, default=1.0)
ap.add_argument("--conc", type=int, default=1)
ap.add_argument("--n", type=int, default=100)
ap.add_argument("--skip", type=int, default=0, help="use prompts starting at index skip (warm-up sets etc.)")
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--vocab_lo", type=int, default=1000)
ap.add_argument("--vocab_hi", type=int, default=30000)
ap.add_argument("--out", required=True)
ap.add_argument("--tag", default="")
ap.add_argument("--timeout", type=float, default=1800)
ap.add_argument("--ban", default="", help="badtok_<model>.json: token ids banned via logit_bias (see badtok.py)")
ap.add_argument("--save_tokens", action="store_true", help="also store the streamed token ids per request (correctness checks)")
a = ap.parse_args()


def lengths(i):
    r = random.Random(f"len-{a.wl}-{a.seed}-{i}")
    if a.wl.startswith("fixed:"):
        _, li, lo = a.wl.split(":")
        return int(li), int(lo)
    if a.wl == "sharegpt":
        li = int(round(math.exp(r.gauss(math.log(432), 0.525))))
        lo = int(round(math.exp(r.gauss(math.log(37), 1.388))))
        return min(max(li, 16), 2048), min(max(lo, 4), 1024)
    if a.wl.startswith("mix:"):
        # mix:SHORT:LONG:P_LONG:OUT -- each request is LONG input tokens with probability P_LONG, else SHORT; OUT output
        _, ls, ll, pl, lo = a.wl.split(":")
        return (int(ll) if r.random() < float(pl) else int(ls)), int(lo)
    raise SystemExit("unknown --wl")


def prompt(i, li):
    r = random.Random(f"prm-{a.seed}-{i}")
    return [r.randrange(a.vocab_lo, a.vocab_hi) for _ in range(li)]


def arrivals(n):
    r = random.Random(f"arr-{a.seed}")
    t, out = 0.0, []
    for _ in range(n):
        out.append(t)
        t += r.expovariate(1.0) / a.rate
    return out


lock = threading.Lock()
fout = open(a.out, "w")
T0 = None


def write(rec):
    with lock:
        fout.write(json.dumps(rec) + "\n")
        fout.flush()


BAN = [[t, False] for t in json.load(open(a.ban))["bad"]] if a.ban and a.ban != "none" else []


def one(idx, arrival):
    li, lo = lengths(idx)
    req = {"prompt": prompt(idx, li), "n_predict": lo, "ignore_eos": True, "stop": [],
           "temperature": 0.0, "stream": True, "cache_prompt": False, "return_tokens": True}
    if BAN:
        req["logit_bias"] = BAN
    body = json.dumps(req).encode()
    rec = {"i": idx, "L_in": li, "L_out_req": lo, "arrival": arrival}
    chunks, final, err, toks = [], None, None, []
    # raw-socket HTTP/1.1 client with a tolerant chunked-transfer parser: llama-server (cpp-httplib) sometimes
    # writes a zero-length chunk ("0\r\n\r\n") in the middle of an SSE stream, which a strict client (http.client)
    # takes as end-of-body -> it closes -> the server cancels the task.  We ignore mid-stream zero chunks and read
    # until the message with "stop": true (or EOF).  n_zero_chunks is recorded.
    nzero = 0
    try:
        s = socket.create_connection((a.host, a.port), timeout=a.timeout)
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        req = (f"POST /completion HTTP/1.1\r\nHost: {a.host}\r\nContent-Type: application/json\r\n"
               f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n").encode() + body
        rec["send"] = time.perf_counter() - T0
        s.sendall(req)
        buf = b""
        def fill():
            nonlocal buf
            d = s.recv(65536)
            if not d:
                return False
            buf += d
            return True
        while b"\r\n\r\n" not in buf:
            if not fill():
                raise IOError("eof in headers")
        head, buf = buf.split(b"\r\n\r\n", 1)
        status = head.split(b"\r\n", 1)[0]
        chunked = b"transfer-encoding: chunked" in head.lower()
        if b" 200 " not in status + b" ":
            err = "http " + status.decode(errors="replace")
        sse = b""
        done = False
        while not done and err is None:
            if chunked:
                while b"\r\n" not in buf:
                    if not fill():
                        done = True; break
                if done:
                    break
                line, buf = buf.split(b"\r\n", 1)
                size = int(line.split(b";")[0].strip() or b"0", 16)
                if size == 0:
                    nzero += 1
                    while len(buf) < 2 and fill():
                        pass
                    buf = buf[2:] if buf[:2] == b"\r\n" else buf
                    continue
                while len(buf) < size + 2:
                    if not fill():
                        done = True; break
                data, buf = buf[:size], buf[size + 2:]
            else:
                if not buf and not fill():
                    break
                data, buf = buf, b""
            t = time.perf_counter() - T0
            sse += data
            while b"\n" in sse:
                ln, sse = sse.split(b"\n", 1)
                ln = ln.strip()
                if not ln.startswith(b"data: "):
                    continue
                d = json.loads(ln[6:])
                nt = len(d.get("tokens") or [])
                if nt:
                    chunks.append([round(t, 6), nt])
                    if a.save_tokens:
                        toks.extend(d["tokens"])
                if d.get("stop"):
                    final = {k: d.get(k) for k in ("tokens_predicted", "tokens_evaluated", "stop_type", "timings")}
                    done = True
                    break
        s.close()
        if final is None and err is None:
            err = "eof without stop message"
    except Exception as e:  # keep failures as data
        err = repr(e)
    rec["n_zero_chunks"] = nzero
    rec["done"] = time.perf_counter() - T0
    rec["chunks"] = chunks
    rec["final"] = final
    rec["err"] = err
    if a.save_tokens:
        rec["toks"] = toks
    write(rec)


hdr = {"header": True, "argv": sys.argv, "args": vars(a), "host": socket.gethostname(), "wall_start": time.time()}
fout.write(json.dumps(hdr) + "\n")
T0 = time.perf_counter()
threads = []
idxs = list(range(a.skip, a.skip + a.n))
if a.mode == "open":
    arr = arrivals(a.n)
    for k, idx in enumerate(idxs):
        dt = arr[k] - (time.perf_counter() - T0)
        if dt > 0:
            time.sleep(dt)
        th = threading.Thread(target=one, args=(idx, arr[k]), daemon=True)
        th.start()
        threads.append(th)
elif a.mode == "burst":
    for idx in idxs[:a.conc]:
        th = threading.Thread(target=one, args=(idx, 0.0), daemon=True)
        th.start()
        threads.append(th)
else:
    q = list(idxs)
    ql = threading.Lock()

    def worker():
        while True:
            with ql:
                if not q:
                    return
                idx = q.pop(0)
            one(idx, time.perf_counter() - T0)

    for _ in range(a.conc):
        th = threading.Thread(target=worker, daemon=True)
        th.start()
        threads.append(th)
for th in threads:
    th.join()
fout.write(json.dumps({"footer": True, "wall": time.perf_counter() - T0}) + "\n")
fout.close()
