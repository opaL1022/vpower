"""health.py -- per-GPU health check for packed jobs: idle clocks_event_reasons / temperature / power (nvidia-smi)
and a fixed GEMM (bf16 8192^3, median of 10). Prints one CSV line per visible GPU: idx,reasons,temp,power,gemm_ms."""
import subprocess, sys, torch, statistics
n = torch.cuda.device_count()
smi = subprocess.run(["nvidia-smi", "--query-gpu=index,clocks_event_reasons.active,temperature.gpu,power.draw",
                      "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip().splitlines()
for i in range(n):
    torch.cuda.set_device(i)
    a = torch.randn(8192, 8192, device=f"cuda:{i}", dtype=torch.bfloat16); b = torch.randn_like(a)
    for _ in range(3): a @ b
    torch.cuda.synchronize(i)
    ts = []
    for _ in range(10):
        e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
        e0.record(); a @ b; e1.record(); torch.cuda.synchronize(i); ts.append(e0.elapsed_time(e1))
    f = [x.strip() for x in smi[i].split(",")] if i < len(smi) else ["?"] * 4
    print(f"{i},{f[1]},{f[2]},{f[3]},{statistics.median(ts):.3f}", flush=True)
