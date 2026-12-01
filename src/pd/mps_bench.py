"""mps_bench.py -- one process (two streams) vs two processes (MPS) for same-GPU PD: does decode keep its protection?
Question (pd/MEASURE.md "一個 process 對兩個 process（MPS）"): Bullet runs prefill and decode in two processes under MPS
with the decode stream at priority -1. Our pd_prio_go runs both streams in one process. Is cross-client stream priority
honoured under MPS, what does MPS itself cost, and is the prefill side any different?

Same kernels / pacing as yld_bench.py (stock m0):
  decode  : stock sgl_kernel FA3 decode bs x ctx (default 128 x 2048, scattered pages), host-paced: after the previous
            call finished, wait U(GAP_LO, GAP_HI) us, then  ev0 probe0 evp FA3-decode probe1 ev1  on the decode stream.
            lat = ev1-ev0, react = evp-ev0 (1-CTA probe: time until the first SM is free for the decode stream).
            probe0/probe1 record %globaltimer (GPU-global, comparable across processes) -> overlap with prefill calls.
            Every 16th call is followed (outside ev0..ev1) by a 1-CTA clock probe (clock64 / globaltimer -> SM MHz).
  prefill : back-to-back (<= 2 queued) CUDA-graph replays on a priority-0 stream, kinds
            fa3:<c>:<n>  persistent FA3 prefill, chunk n on context c (grid = #SMs)
            moe          Triton fused_moe fp8 w8a8 block128, M=2048 tokens, 128 experts top-8, own ~600 MB weights
                         (non-persistent: grid = tiles; this is the load where stream priority can act)
            each prefill call is bracketed by two 1-CTA %globaltimer probes (outside the graph).
Arms (label -> who runs what; "W1"/"W2"/"W3" are long-lived worker processes of one session):
  session "one"  (no MPS daemon; W1, W2 plain CUDA contexts)
    soloD   W1 decode prio -1, nothing else            soloP:<k>  W2 prefill k alone
    C1:<k>  W1 decode prio -1 + prefill prio 0 (one process, two streams; = yld_bench stock m0)
    C0:<k>  W1 decode prio 0  + prefill prio 0 (control: does priority matter for this load at all?)
    T1:<k>  W1 decode prio -1, W2 prefill (two processes, no MPS = time slicing; reference, capped)
  session "mps"  (user MPS daemon, no CUDA_MPS_ACTIVE_THREAD_PERCENTAGE; W1, W2, W3 MPS clients; W3 has
                  CUDA_MPS_CLIENT_PRIORITY=1 = below normal, if the driver honours it)
    soloD / soloP:<k> as above under MPS (MPS overhead, factor 2)
    C1m:<k> one process under MPS (separates "MPS" from "two processes")
    M1:<k>  W1 decode prio -1, W2 prefill               (Bullet-style)
    M0:<k>  W1 decode prio 0,  W2 prefill               (does stream priority cross MPS clients?)
    M1lo:<k> W1 decode prio -1, W3 prefill (client priority 1)  (exploratory; MPS-level priority)
usage: python mps_bench.py coord --out DIR        (coordinator: starts/stops MPS, spawns workers, runs reps)
       python mps_bench.py worker                 (spawned by the coordinator; JSON commands on stdin)
env:   MB_REPS=3 MB_P="fa3:4096:2048,fa3:16384:2048,moe" MB_D=128:2048 MB_NDEC=800 MB_ARM_S=3.0 MB_T1_S=1.5
       MB_SOLO_S=0.8 MB_SESSIONS=one,mps MB_BUDGET_S=420 MPS_BASE=/tmp/$USER/<private dir> YK_LIB=.../yld_k.so
"""
import base64, ctypes, hashlib, json, os, pickle, random, select, shutil, signal, statistics, subprocess, sys, threading, time

ROLE = sys.argv[1] if len(sys.argv) > 1 else "coord"

class LineReader:
    """line reader on a raw fd with its own buffer (select() on a buffered text stream can miss lines already read ahead)"""
    def __init__(s, fd): s.fd = fd; s.buf = b""
    def poll(s, timeout=0.0):
        if b"\n" in s.buf: return True
        r, _, _ = select.select([s.fd], [], [], timeout)
        if r:
            chunk = os.read(s.fd, 65536)
            if not chunk: raise EOFError
            s.buf += chunk
        return b"\n" in s.buf
    def readline(s, timeout=None):
        t = time.time()
        while not s.poll(0.5 if timeout is None else max(0.0, min(0.5, timeout - (time.time() - t)))):
            if timeout is not None and time.time() - t > timeout: return None
        line, _, s.buf = s.buf.partition(b"\n"); return line.decode(errors="replace")

def q(xs, p):
    xs = sorted(xs); return xs[min(len(xs) - 1, int(p * (len(xs) - 1) + 0.5))] if xs else None

# ======================================================================================= worker
def worker():
    import torch
    dev = torch.device("cuda"); props = torch.cuda.get_device_properties(0); NSM = props.multi_processor_count
    torch.cuda.init(); _f0, _tot = torch.cuda.mem_get_info()   # free memory right after this process's context exists
    yk = ctypes.CDLL(os.environ["YK_LIB"])
    for f in ("yk_probe", "yk_clk"): getattr(yk, f).restype = ctypes.c_int
    def sp(s): return ctypes.c_void_p(s.cuda_stream)
    def vp(t): return ctypes.c_void_p(t.data_ptr())
    out = sys.stdout
    def send(tag, d): out.write(tag + " " + json.dumps(d) + "\n"); out.flush()

    S = {-1: torch.cuda.Stream(priority=-1), 0: torch.cuda.Stream(priority=0)}
    S_P = torch.cuda.Stream(priority=0)
    S_CLK = torch.cuda.Stream(priority=-1)
    lo, hi = torch.cuda.Stream.priority_range() if hasattr(torch.cuda.Stream, "priority_range") else (None, None)
    pr = lambda st: getattr(st, "priority", None)
    info = dict(pid=os.getpid(), nsm=NSM, name=props.name, prio_range=[lo, hi], prio_dec_hi=pr(S[-1]), prio_dec_lo=pr(S[0]),
                prio_pre=pr(S_P), mps_pipe=os.environ.get("CUDA_MPS_PIPE_DIRECTORY"), mps_thr=os.environ.get("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"),
                mps_client_prio=os.environ.get("CUDA_MPS_CLIENT_PRIORITY"), cvd=os.environ.get("CUDA_VISIBLE_DEVICES"),
                affinity=sorted(os.sched_getaffinity(0)))

    from sgl_kernel.flash_attn import flash_attn_with_kvcache as fa
    HQ, HK, D = 32, 4, 128; SCALE = D ** -0.5
    gen = torch.Generator(device=dev); gen.manual_seed(7)
    bs, L = (int(x) for x in os.environ.get("MB_D", "128:2048").split(":"))
    kcd = torch.randn(bs * L + 8, 1, HK, D, device=dev, dtype=torch.bfloat16, generator=gen)
    vcd = torch.randn(bs * L + 8, 1, HK, D, device=dev, dtype=torch.bfloat16, generator=gen)
    ptd = torch.randperm(bs * L, device=dev, generator=gen).to(torch.int32).view(bs, L)
    qd = torch.randn(bs, 1, HQ, D, device=dev, dtype=torch.bfloat16, generator=gen)
    sld = torch.full((bs,), L, device=dev, dtype=torch.int32)
    def dec_call():
        r = fa(q=qd, k_cache=kcd, v_cache=vcd, page_table=ptd, cache_seqlens=sld, max_seqlen_q=1, softmax_scale=SCALE, causal=True)
        return r[0] if isinstance(r, (tuple, list)) else r

    PK = os.environ.get("MB_P", "fa3:4096:2048,fa3:16384:2048,moe").split(",")
    PRE = {}   # kind -> (fn(out_or_None), out_shape or None)
    for k in PK:
        if k.startswith("fa3:"):
            _, c, n = k.split(":"); c, n = int(c), int(n); P = c + n + 8
            kc = torch.randn(P, 1, HK, D, device=dev, dtype=torch.bfloat16, generator=gen)
            vc = torch.randn(P, 1, HK, D, device=dev, dtype=torch.bfloat16, generator=gen)
            qq = torch.randn(n, HQ, D, device=dev, dtype=torch.bfloat16, generator=gen)
            pt = torch.arange(c + n, device=dev, dtype=torch.int32).view(1, c + n)
            sl = torch.tensor([c + n], device=dev, dtype=torch.int32); cuq = torch.tensor([0, n], device=dev, dtype=torch.int32)
            def f(o, kc=kc, vc=vc, qq=qq, pt=pt, sl=sl, cuq=cuq, n=n):
                r = fa(q=qq, k_cache=kc, v_cache=vc, page_table=pt, cache_seqlens=sl, cu_seqlens_q=cuq, max_seqlen_q=n,
                       softmax_scale=SCALE, causal=True, out=o)
                return r[0] if isinstance(r, (tuple, list)) else r
            PRE[k] = (f, (n, HQ, D))
        elif k == "moe":
            from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
            set_global_server_args_for_scheduler(ServerArgs(model_path=os.environ.get("X2_MODEL", "/work/<user>/models/Qwen3-30B-A3B-Instruct-2507-FP8")))
            from sglang.srt.layers.moe.moe_runner import MoeRunnerConfig
            from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import fused_moe
            from sglang.srt.layers.moe.topk import StandardTopKOutput
            E, H, I, TOP = 128, 2048, 768, 8
            mcfg = MoeRunnerConfig(inplace=True)
            w1 = (torch.randn(E, 2 * I, H, device=dev, generator=gen) * 0.05).to(torch.float8_e4m3fn)
            w2 = (torch.randn(E, H, I, device=dev, generator=gen) * 0.05).to(torch.float8_e4m3fn)
            s1 = torch.rand(E, 2 * I // 128, H // 128, device=dev, generator=gen) * 0.01
            s2 = torch.rand(E, H // 128, I // 128, device=dev, generator=gen) * 0.01
            tk = torch.stack([torch.randperm(E, device=dev, generator=gen)[:TOP] for _ in range(2048)]).to(torch.int32)
            rp = StandardTopKOutput(topk_weights=torch.full((2048, TOP), 1 / TOP, device=dev), topk_ids=tk, router_logits=torch.zeros(2048, E, device=dev))
            x0 = torch.randn(2048, H, device=dev, dtype=torch.bfloat16, generator=gen); xb = x0.clone()
            def f(o, xb=xb, x0=x0):
                xb.copy_(x0)
                fused_moe(xb, w1, w2, rp, moe_runner_config=mcfg, use_fp8_w8a8=True, w1_scale=s1, w2_scale=s2, block_shape=[128, 128])
                if o is not None: o.copy_(xb)
                return xb
            PRE[k] = (f, (2048, H))
    # references (computed before any concurrency; hashed so sessions can be compared: does MPS change numerics?)
    def h(t): return hashlib.sha1(t.contiguous().view(torch.int16).cpu().numpy().tobytes()).hexdigest()[:16]
    REF = {}
    with torch.cuda.stream(S_P):
        for k, (f, shp) in PRE.items():
            REF[k] = f(None).clone()
    with torch.cuda.stream(S[-1]):
        REF_D = dec_call().clone()
    torch.cuda.synchronize()
    info["ref_hash"] = {k: h(v) for k, v in REF.items()}; info["ref_hash_dec"] = h(REF_D)
    info["mem_free_at_ctx_GiB"] = round(_f0 / 2**30, 2); info["mem_total_GiB"] = round(_tot / 2**30, 2)

    GR = {}
    def graph(k, o):
        key = (k, o.data_ptr())
        if key in GR: return GR[key]
        f = PRE[k][0]
        with torch.cuda.stream(S_P):
            for _ in range(2): f(o)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=torch.cuda.graph_pool_handle(), stream=S_P):
                f(o)
            torch.cuda.synchronize(); g.replay(); torch.cuda.synchronize()
        GR[key] = g; return g
    OUTS = {k: [torch.empty(*shp, device=dev, dtype=torch.bfloat16) for _ in range(3)] for k, (f, shp) in PRE.items()}   # 2 main + 1 side
    for k in PRE:
        for o in OUTS[k]: graph(k, o)
    with torch.cuda.stream(S[-1]): dec_call()
    with torch.cuda.stream(S[0]): dec_call()
    torch.cuda.synchronize()
    MAXD, MAXP, MAXC = 20000, 40000, 4096
    pb_d0 = torch.zeros(2 * MAXD + 8, dtype=torch.int64, device=dev); pb_d1 = torch.zeros_like(pb_d0)
    pb_p0 = torch.zeros(2 * MAXP + 8, dtype=torch.int64, device=dev); pb_p1 = torch.zeros_like(pb_p0)
    cb = torch.zeros(2 * MAXC + 8, dtype=torch.int64, device=dev)
    CLK_IT = int(os.environ.get("MB_CLK_IT", "60000"))
    GAP_LO, GAP_HI = float(os.environ.get("MB_GAP_LO", "100")), float(os.environ.get("MB_GAP_HI", "500"))
    info["mem_free_ready_GiB"] = round(torch.cuda.mem_get_info()[0] / 2**30, 2); info["torch_reserved_GiB"] = round(torch.cuda.memory_reserved() / 2**30, 2)
    send("ready", info)

    IN = LineReader(0)

    def run(cmd):
        dec = cmd.get("dec", False); prek = cmd.get("pre"); dprio = cmd.get("dprio", -1); max_s = cmd.get("max_s", 3.0)
        ndec = cmd.get("ndec", 800); sD = S[dprio]; stop_on_stdin = cmd.get("stop_on_stdin", False)
        rnd = random.Random(cmd.get("seed", 1))
        pev = []; dev_ev = []; checks = []; npre = 0; i_dec = 0; nclk = 0; last_d = None; next_dec = None
        send("armready", dict(id=cmd["id"]))
        go = json.loads(IN.readline().split(" ", 1)[1])
        while time.time() < go["t0"]: pass
        t_start = time.time(); next_dec = time.perf_counter(); stopped_by = "time"; last_clk = time.perf_counter(); last_in = 0.0
        while True:
            now = time.perf_counter(); el = time.time() - t_start
            if el > max_s: stopped_by = "max_s"; break
            if dec and i_dec >= ndec: stopped_by = "ndec"; break
            if stop_on_stdin and now - last_in > 0.001:
                last_in = now
                if IN.poll(0.0): IN.readline(); stopped_by = "stop"; break
            busy = True
            if prek:
                pend = sum(1 for (_, b, _) in pev[-4:] if not b.query())
                if pend < 2 and npre < MAXP:
                    e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
                    chk = (npre % 16 == 15) and prek.startswith("fa3")
                    o = OUTS[prek][2] if chk else OUTS[prek][npre % 2]
                    with torch.cuda.stream(S_P):
                        if chk: o.fill_(float("nan"))
                        e0.record(S_P); yk.yk_probe(sp(S_P), vp(pb_p0), npre); GR[(prek, o.data_ptr())].replay()
                        yk.yk_probe(sp(S_P), vp(pb_p1), npre); e1.record(S_P)
                        if chk: c = torch.empty_like(o); c.copy_(o); checks.append(c)
                    pev.append((e0, e1, chk)); npre += 1; busy = False
            if dec and next_dec is not None and now >= next_dec and (last_d is None or last_d.query()):
                e0 = torch.cuda.Event(enable_timing=True); ep = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
                with torch.cuda.stream(sD):
                    e0.record(sD); yk.yk_probe(sp(sD), vp(pb_d0), i_dec); ep.record(sD)
                    dec_call(); yk.yk_probe(sp(sD), vp(pb_d1), i_dec); e1.record(sD)
                    if i_dec % 16 == 8 and nclk < MAXC:
                        yk.yk_clk(sp(sD), CLK_IT, vp(cb), nclk); nclk += 1
                dev_ev.append((e0, ep, e1)); last_d = e1; i_dec += 1; next_dec = None; busy = False
            if dec and next_dec is None and last_d.query():
                next_dec = time.perf_counter() + rnd.uniform(GAP_LO, GAP_HI) * 1e-6
            if not dec and prek and not stop_on_stdin and now - last_clk > 0.002 and nclk < MAXC:   # prefill-only arms: clock probe on a side stream
                yk.yk_clk(sp(S_CLK), CLK_IT, vp(cb), nclk); nclk += 1; last_clk = now
            if busy: time.sleep(0.00005)
        torch.cuda.synchronize(); t_end = time.time()
        res = dict(id=cmd["id"], pid=os.getpid(), t_start=t_start, t_end=t_end, stopped_by=stopped_by, dprio=dprio if dec else None,
                   dec_stream_prio=getattr(sD, "priority", None) if dec else None)
        if nclk:
            c = cb[:2 * nclk].view(-1, 2).cpu().tolist()
            mhz = [cy / ns * 1e3 for ns, cy in c if ns > 0]
            res.update(clk_n=len(mhz), clk_MHz_p50=q(mhz, .5), clk_MHz_p10=q(mhz, .1), clk_MHz_min=min(mhz) if mhz else None)
        if dec:
            ev = dev_ev[5:]
            lat = [x.elapsed_time(z) * 1e3 for (x, y, z) in ev]; rea = [x.elapsed_time(y) * 1e3 for (x, y, z) in ev]
            g0 = pb_d0[:2 * i_dec].view(-1, 2)[5:, 0].cpu().tolist(); g1 = pb_d1[:2 * i_dec].view(-1, 2)[5:, 0].cpu().tolist()
            with torch.cuda.stream(sD): od = dec_call().clone()
            torch.cuda.synchronize()
            res.update(n_dec=len(lat), lat_p50=q(lat, .5), lat_p90=q(lat, .9), lat_p99=q(lat, .99), lat_mean=statistics.mean(lat) if lat else None,
                       lat_max=max(lat) if lat else None, react_p50=q(rea, .5), react_p90=q(rea, .9), react_p99=q(rea, .99),
                       react_max=max(rea) if rea else None, dec_bitwise=bool(torch.equal(od, REF_D)),
                       lat_raw=[round(v, 1) for v in lat], react_raw=[round(v, 1) for v in rea], g_dec=list(zip(g0, g1)))
        if prek:
            pe = pev[3:-1] if len(pev) > 6 else pev
            per = [x.elapsed_time(y) * 1e3 for (x, y, _) in pe]
            gaps = [pe[k][1].elapsed_time(pe[k + 1][0]) * 1e3 for k in range(len(pe) - 1)]
            span = pe[0][0].elapsed_time(pe[-1][1]) * 1e3 if pe else None
            n = min(npre, MAXP)
            gp0 = pb_p0[:2 * n].view(-1, 2)[:, 0].cpu().tolist(); gp1 = pb_p1[:2 * n].view(-1, 2)[:, 0].cpu().tolist()
            bad = sum(1 for c in checks if not torch.equal(c, REF[prek]))
            res.update(n_pre=len(pe), pre_call_p50=q(per, .5), pre_span_per_call=span / len(pe) if pe else None,
                       pre_gap_p50=q(gaps, .5), pre_gap_mean=statistics.mean(gaps) if gaps else None, n_checked=len(checks), n_bad=bad,
                       g_pre=list(zip(gp0, gp1)))
        send("res", res)

    while True:
        try: line = IN.readline()
        except EOFError: break
        if not line.strip(): continue
        op, _, rest = line.strip().partition(" ")
        cmd = json.loads(rest) if rest else {}
        if op == "arm": run(cmd)
        elif op == "ipc_export":   # CUDA IPC handle of a 64 MB tensor (what Bullet does for weights / KV), via torch reductions
            t = torch.arange(16 << 20, device=dev, dtype=torch.int32); torch.cuda.synchronize()
            from torch.multiprocessing.reductions import reduce_tensor
            fn, args = reduce_tensor(t); globals()["_ipc_keep"] = t
            send("ipc", dict(blob=base64.b64encode(pickle.dumps((fn, args))).decode(), sum=int(t[:1000].sum())))
        elif op == "ipc_import":
            t0 = time.perf_counter()
            try:
                fn, args = pickle.loads(base64.b64decode(cmd["blob"])); t = fn(*args); torch.cuda.synchronize(); t1 = time.perf_counter()
                v = int(t[:1000].sum()); ok = (v == cmd["sum"])
                y = t.float().sum(); torch.cuda.synchronize(); t2 = time.perf_counter()
                send("ipc", dict(ok=ok, open_ms=(t1 - t0) * 1e3, first_read_ms=(t2 - t1) * 1e3))
            except Exception as ex:
                send("ipc", dict(ok=False, err=repr(ex)[:300]))
        elif op == "quit": break
    send("bye", {})

def fake_worker():
    """MB_FAKE=1: protocol-only worker (no CUDA) for an offline dry run of the coordinator (0 SU)"""
    IN = LineReader(0)
    def send(tag, d): sys.stdout.write(tag + " " + json.dumps(d) + "\n"); sys.stdout.flush()
    time.sleep(0.2); send("ready", dict(pid=os.getpid(), nsm=132, fake=True, mps_client_prio=os.environ.get("CUDA_MPS_CLIENT_PRIORITY")))
    while True:
        try: line = IN.readline()
        except EOFError: break
        op, _, rest = line.strip().partition(" "); cmd = json.loads(rest) if rest else {}
        if op == "arm":
            send("armready", dict(id=cmd["id"])); go = json.loads(IN.readline().split(" ", 1)[1])
            while time.time() < go["t0"]: pass
            t_start = time.time(); stopped = "max_s"
            while time.time() - t_start < cmd.get("max_s", 1):
                if cmd.get("dec") and time.time() - t_start > 0.1: stopped = "ndec"; break
                if cmd.get("stop_on_stdin") and IN.poll(0.001): IN.readline(); stopped = "stop"; break
                time.sleep(0.001)
            r = dict(id=cmd["id"], pid=os.getpid(), t_start=t_start, t_end=time.time(), stopped_by=stopped)
            if cmd.get("dec"): r.update(lat_p99=1.0, react_p99=1.0, g_dec=[[1, 2], [5, 6]])
            if cmd.get("pre"): r.update(pre_call_p50=1.0, g_pre=[[0, 3]])
            send("res", r)
        elif op == "ipc_export": send("ipc", dict(blob="", sum=0))
        elif op == "ipc_import": send("ipc", dict(ok=True, open_ms=0.0))
        elif op == "quit": break
    send("bye", {})

# ======================================================================================= coordinator
class W:
    def __init__(s, name, env, cpu, log):
        s.name = name
        s.p = subprocess.Popen(["taskset", "-c", str(cpu), sys.executable, os.path.abspath(__file__), "worker"], env=env,
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(log, "a"), text=True, bufsize=1)
        s.info = None; s.rd = LineReader(s.p.stdout.fileno())
    def send(s, op, d=None): s.p.stdin.write(op + " " + json.dumps(d or {}) + "\n"); s.p.stdin.flush()
    def recv(s, tag, timeout=600):
        t = time.time()
        while time.time() - t < timeout:
            try: line = s.rd.readline(timeout=1.0)
            except EOFError: raise RuntimeError(f"{s.name} closed stdout rc={s.p.poll()}")
            if line is None:
                if s.p.poll() is not None: raise RuntimeError(f"{s.name} exited rc={s.p.returncode}")
                continue
            tg, _, rest = line.strip().partition(" ")
            if tg == tag: return json.loads(rest)
            print(f"   [{s.name}] {line.strip()[:200]}", flush=True)
        raise TimeoutError(f"{s.name} waiting for {tag}")
    def close(s):
        try: s.send("quit"); s.recv("bye", timeout=20)
        except Exception: pass
        try: s.p.wait(timeout=10)
        except Exception: s.p.kill()

def coord():
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("role"); ap.add_argument("--out", required=True); a = ap.parse_args()
    OUT = a.out; os.makedirs(OUT, exist_ok=True)
    T0 = time.time(); BUDGET = float(os.environ.get("MB_BUDGET_S", "420"))
    REPS = int(os.environ.get("MB_REPS", "3")); PK = os.environ.get("MB_P", "fa3:4096:2048,fa3:16384:2048,moe").split(",")
    NDEC = int(os.environ.get("MB_NDEC", "800")); ARM_S = float(os.environ.get("MB_ARM_S", "3.0"))
    T1_S = float(os.environ.get("MB_T1_S", "1.5")); SOLO_S = float(os.environ.get("MB_SOLO_S", "0.8"))
    SESS = os.environ.get("MB_SESSIONS", "one,mps").split(",")
    cpus = sorted(os.sched_getaffinity(0)); print(f"coord cpus {cpus}", flush=True)
    cpu_of = lambda i: cpus[i % len(cpus)]
    if len(cpus) >= 4: os.sched_setaffinity(0, {cpus[-1]})   # coordinator + nvidia-smi sampler on the spare core (workers on cpus[0..2])
    base_env = {k: v for k, v in os.environ.items() if not k.startswith("CUDA_MPS_")}
    G = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    # one nvidia-smi sampler for the whole run (coordinator env = the job's GPU ordinal, not an MPS-relative one)
    SMI = []
    def sampler():
        p = subprocess.Popen(["nvidia-smi", "-i", G, "--query-gpu=power.draw,clocks.sm,clocks_event_reasons.active", "--format=csv,noheader,nounits",
                              "-lms", "100"], stdout=subprocess.PIPE, text=True)
        for line in p.stdout: SMI.append((time.time(), line.strip()))
    threading.Thread(target=sampler, daemon=True).start()
    def smi(t0, t1):
        pw, ck, rs = [], [], set()
        for (t, r) in SMI:
            if t0 <= t <= t1 and r:
                try:
                    x = [v.strip() for v in r.split(",")]; pw.append(float(x[0])); ck.append(float(x[1])); rs.add(x[2])
                except Exception: pass
        return dict(smi_MHz=statistics.median(ck) if ck else None, smi_MHz_min=min(ck) if ck else None,
                    power_W=round(statistics.mean(pw), 1) if pw else None, reasons="|".join(sorted(rs)), n_smi=len(ck))
    LOG = open(os.path.join(OUT, "mb.jsonl"), "a")
    def emit(d):
        slim = {k: (round(v, 2) if isinstance(v, float) else v) for k, v in d.items() if k not in ("lat_raw", "react_raw", "g_dec", "g_pre")}
        print("arm " + json.dumps(slim), flush=True); LOG.write(json.dumps(d) + "\n"); LOG.flush()

    def overlap(gd, gp):
        """fraction of decode calls (probe0 time) that fall inside some prefill call [probe_before, probe_after] (GPU-global ns)"""
        if not gd or not gp: return None
        iv = sorted((s, e) for s, e in gp if e > s); j = 0; hit = 0
        for s0, _ in sorted(gd):
            while j < len(iv) and iv[j][1] < s0: j += 1
            if j < len(iv) and iv[j][0] <= s0 <= iv[j][1]: hit += 1
        return hit / len(gd)

    def arm(sess, rep, label, pk, wd, wp, dprio=-1, max_s=ARM_S):
        """wd = worker running decode (or None), wp = worker running prefill (or None); wd is wp for one-process arms"""
        cid = f"{sess}.{rep}.{label}.{pk}"; seed = hash(cid) & 0xffff
        acts = []
        if wd is not None and wd is wp:
            wd.send("arm", dict(id=cid, dec=True, pre=pk, dprio=dprio, ndec=NDEC, max_s=max_s, seed=seed)); acts = [wd]
        else:
            if wd is not None: wd.send("arm", dict(id=cid, dec=True, pre=None, dprio=dprio, ndec=NDEC, max_s=max_s, seed=seed)); acts.append(wd)
            if wp is not None:
                wp.send("arm", dict(id=cid, dec=False, pre=pk, max_s=(max_s + 1.0) if wd is not None else SOLO_S, stop_on_stdin=wd is not None, seed=seed))
                acts.append(wp)
        for w in acts: w.recv("armready", timeout=120)
        t0 = time.time() + 0.05
        for w in acts: w.send("go", dict(t0=t0))
        res = {}
        if wd is not None:
            res["d"] = wd.recv("res", timeout=max_s + 60)
        if wp is not None and wp is not wd:
            if wd is not None: wp.send("stop")
            res["p"] = wp.recv("res", timeout=max_s + 60)
        r = dict(sess=sess, rep=rep, label=label, pk=pk)
        d = res.get("d", {}); p = res.get("p", d if (wd is not None and wd is wp) else {})
        for k, v in d.items(): r[k] = v
        for k, v in p.items():
            if not d or k.startswith("pre_") or k in ("n_pre", "n_checked", "n_bad", "g_pre"): r[k] = v
        if d and "p" in res: r.update(pid_p=res["p"].get("pid"), p_stopped_by=res["p"].get("stopped_by"))
        if wd is not None and wp is not None:
            r["overlap"] = overlap(d.get("g_dec"), p.get("g_pre"))
        r.update(smi(min(x.get("t_start", t0) for x in res.values()), max(x.get("t_end", t0) for x in res.values())))
        emit(r)

    def mps_ctl(cmd, env):
        try:
            return subprocess.run(["nvidia-cuda-mps-control"], input=cmd + "\n", env=env, capture_output=True, text=True, timeout=10).stdout.strip()
        except Exception as ex:
            return f"ERR {ex!r}"

    first = True
    order = []
    for rep in range(REPS):
        ss = SESS[:] if rep % 2 == 0 else SESS[::-1]
        order += [(rep, s) for s in ss]
    print(f"session order {order}", flush=True)
    for (rep, sess) in order:
        if time.time() - T0 > BUDGET: print(f"BUDGET reached before {sess} rep {rep}", flush=True); break
        print(f"== session {sess} rep {rep} {time.strftime('%T')}", flush=True)
        env = dict(base_env); mps_env = None; mpsd = None
        if sess == "mps":
            mpsd = os.path.join(os.environ["MPS_BASE"], f"s{rep}")
            os.makedirs(mpsd + "/pipe", mode=0o700); os.makedirs(mpsd + "/log", mode=0o700)
            mps_env = dict(base_env, CUDA_MPS_PIPE_DIRECTORY=mpsd + "/pipe", CUDA_MPS_LOG_DIRECTORY=mpsd + "/log")
            try:
                rc = subprocess.run(["nvidia-cuda-mps-control", "-d"], env=mps_env, capture_output=True, text=True, timeout=20)
                print(f"   mps daemon -d rc={rc.returncode} {rc.stdout.strip()} {rc.stderr.strip()}", flush=True)
            except Exception as ex:
                print(f"SESSION ERROR mps daemon start failed: {ex!r}", flush=True); continue
            time.sleep(1.0)
            if rep == order[0][0] or first:
                print("   mps help: " + mps_ctl("help", mps_env).replace("\n", " | ")[:1500], flush=True)
            env = dict(mps_env, CUDA_VISIBLE_DEVICES="0")
        names = ["W1", "W2"] + (["W3"] if sess == "mps" else [])
        ws = {}
        try:
            for i, nm in enumerate(names):
                e = dict(env)
                if nm == "W3": e["CUDA_MPS_CLIENT_PRIORITY"] = "1"
                ws[nm] = W(nm, e, cpu_of(i), os.path.join(OUT, f"worker_{sess}{rep}_{nm}.log"))
                if first and i == 0:   # first worker of the run alone: warms the Triton cache before the others compile in parallel
                    ws[nm].info = ws[nm].recv("ready", timeout=240); first = False
            for nm, w in ws.items():
                if w.info is None: w.info = w.recv("ready", timeout=240)
                print(f"   {nm} ready {json.dumps(w.info)}", flush=True)
            if sess == "mps":
                srv = mps_ctl("get_server_list", mps_env); print(f"   mps server list: {srv}", flush=True)
                for sid in srv.split():
                    print(f"   mps clients of {sid}: {mps_ctl('get_client_list ' + sid, mps_env)}  (worker pids {[w.info['pid'] for w in ws.values()]})", flush=True)
            W1, W2 = ws["W1"], ws["W2"]
            if rep == 0:   # CUDA IPC check (functional + open cost), W2 -> W1
                W2.send("ipc_export"); ex = W2.recv("ipc"); W1.send("ipc_import", ex); im = W1.recv("ipc")
                emit(dict(sess=sess, rep=rep, label="ipc", **im))
            arm(sess, rep, "soloD", None, W1, None, dprio=-1)
            for pk in PK: arm(sess, rep, "soloP", pk, None, W2)
            plan = []
            for pk in PK:
                if sess == "one":
                    plan += [("C1", pk, W1, W1, -1), ("C0", pk, W1, W1, 0), ("T1", pk, W1, W2, -1)]
                else:
                    plan += [("C1m", pk, W1, W1, -1), ("M1", pk, W1, W2, -1), ("M0", pk, W1, W2, 0), ("M1lo", pk, W1, ws["W3"], -1)]
            random.Random(rep * 31 + len(sess)).shuffle(plan)
            for (lab, pk, wd, wp, pr) in plan:
                arm(sess, rep, lab, pk, wd, wp, dprio=pr, max_s=T1_S if lab == "T1" else ARM_S)
        except Exception as ex:
            print(f"SESSION ERROR {sess} rep {rep}: {ex!r}", flush=True)
        finally:
            for w in ws.values(): w.close()
            if sess == "mps":
                print("   mps quit: " + mps_ctl("quit", mps_env), flush=True)
                for _ in range(40):
                    if subprocess.run(["pgrep", "-u", str(os.getuid()), "-f", "nvidia-cuda-mps"], capture_output=True).returncode != 0: break
                    time.sleep(0.25)
                dst = os.path.join(OUT, f"mps_log_s{rep}"); shutil.copytree(mpsd + "/log", dst, dirs_exist_ok=True)
    print(f"mb done {time.time() - T0:.0f} s", flush=True)

if __name__ == "__main__":
    if ROLE == "worker": fake_worker() if os.environ.get("MB_FAKE") else worker()
    else: coord()
