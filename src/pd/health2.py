"""health2.py -- per-GPU health check (pack5): idle clocks_event_reasons / temperature / power (nvidia-smi), a fixed
GEMM (bf16 8192^3, median of 10) and a SUSTAINED load: back-to-back bf16 GEMMs on every visible GPU at once for
LOAD_S seconds (default 60) while nvidia-smi samples the SM clock every second; reports the median SM clock of the
second half of the window (power-cap / thermal throttling under load, which the idle GEMM cannot see; hgpn141 ran at
1,725 MHz under serving load vs ~1,920 elsewhere).
Prints one CSV line per visible GPU: idx,reasons,temp,power,gemm_ms,load_mhz,load_reasons"""
import subprocess, sys, os, time, threading, statistics, collections, torch
LOAD_S = float(os.environ.get("LOAD_S", "60"))
n = torch.cuda.device_count()
q = lambda f: subprocess.run(["nvidia-smi", f"--query-gpu={f}", "--format=csv,noheader,nounits"], capture_output=True,
                             text=True).stdout.strip().splitlines()
smi = q("index,clocks_event_reasons.active,temperature.gpu,power.draw")
gemm = {}
for i in range(n):
    torch.cuda.set_device(i)
    a = torch.randn(8192, 8192, device=f"cuda:{i}", dtype=torch.bfloat16); b = torch.randn_like(a)
    for _ in range(3): a @ b
    torch.cuda.synchronize(i)
    ts = []
    for _ in range(10):
        e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
        e0.record(); a @ b; e1.record(); torch.cuda.synchronize(i); ts.append(e0.elapsed_time(e1))
    gemm[i] = statistics.median(ts)
stop = threading.Event()
def burn(i):
    torch.cuda.set_device(i)
    a = torch.randn(8192, 8192, device=f"cuda:{i}", dtype=torch.bfloat16); b = torch.randn_like(a); c = torch.empty_like(a)
    while not stop.is_set():
        for _ in range(20): torch.matmul(a, b, out=c)
        torch.cuda.synchronize(i)
th = [threading.Thread(target=burn, args=(i,), daemon=True) for i in range(n)]
for t in th: t.start()
samp = collections.defaultdict(list); rs = collections.defaultdict(collections.Counter)
t0 = time.time()
while time.time() - t0 < LOAD_S:
    for k, line in enumerate(q("clocks.sm,clocks_event_reasons.active")):
        if k >= n: break
        mhz, r = [x.strip() for x in line.split(",")]
        if time.time() - t0 > LOAD_S / 2:
            samp[k].append(int(mhz)); rs[k][r] += 1
    time.sleep(1.0)
stop.set()
for t in th: t.join()
for i in range(n):
    f = [x.strip() for x in smi[i].split(",")] if i < len(smi) else ["?"] * 4
    m = statistics.median(samp[i]) if samp[i] else 0
    r = rs[i].most_common(1)[0][0] if rs[i] else "?"
    print(f"{i},{f[1]},{f[2]},{f[3]},{gemm[i]:.3f},{m:.0f},{r}", flush=True)
