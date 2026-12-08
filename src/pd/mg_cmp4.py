"""mg_cmp4.py -- validity + report for the 4-GPU comparison (pd/MULTIGPU_4GPU_COMPARE.md sections 2.3 / 3.2 / 4.4).
usage: python3 mg_cmp4.py <run dir ($OUT of one jsrv53 run)> <kind a|c|ph|smoke> M=<arm> [S=<arm>] [S2=<arm>] [D=<arm>] [Mp=<arm>]
                          [nreq=warm=64,solo=64,r16=2000,...] [meta=<ph_meta.json>] [ngpu=4]
Arms: x2<base> (two TP2 instances behind sglang_router; files <arm>.i<k>.*) or xpd* (cross-GPU disagg; <arm>.{prefill,decode}.log).
Validity (FAIL lines; exit 1 if any):
  every arm: each phase json completed == requested; router log without 5xx; no 'Traceback' / 'HANG' / 'Errno 98' before SIGTERM.
  x2 M + S pairs: per instance k, mg_gate2.py on a view dir (instance-k files under the arm's plain names; the shared client jsons),
    mixed vs PD arm; mg_snap.py S1 for every PD arm; for '_dcap' arms the section 51 effect lines per instance (CA grid cap,
    NCCL_MAX_CTAS) and no 'ca' backend on the prefill group. Mp (and S2) x2 arms: clean logs per instance.
  x2 balance: per rate phase, |n0 - n1| / mean <= 5% (sum of '#new-seq' of TP0 'Prefill batch' lines inside the phase window).
  D: NIXL UCX backend initialised in both logs; UCX protocol info shows cuda_ipc; 0 KV-transfer error lines; hook inert under
    disagg (no '[vp_tp2 rX] router installed' / '[vp_pdmux]' lines); server_info base_gpu_id P 0 / D = TP.
Client CPUs (jsrv53 clicpu.txt): busiest client CPU's busy share over the arrival period (last `duration` s of the bench
  window before a 3 s tail); FAIL if its 1-s peak reaches 95%.
Report: score_multi v1 / deadline k=3 per arm (SLO = M's solo), the same per GPU (/ ngpu); tails per rate (TTFT p50/p90, TPOT
  p50, P99 ITL); per phase and per GPU pair: mean utilization.gpu, mean power, energy, J per v1-good output token.
  kind ph: attainment (v1, k=3) of the whole trace, per segment and per segment second half (by request index), with per-segment
  telemetry on the nominal segment windows (trace start + cumulative count / rate)."""
import bisect
import datetime as dt
import glob
import json
import os
import re
import statistics as st
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
D = sys.argv[1]
KIND = sys.argv[2]
A = dict(x.split("=", 1) for x in sys.argv[3:])
NG = int(A.get("ngpu", 4))
DEF = {"a": "warm=64,solo=64," + ",".join(f"r{r}=2000" for r in (16, 24, 32, 40, 48, 56, 64)),
       "c": "warm=64,solo=64," + ",".join(f"r{r}=1200" for r in (4, 6, 8, 10, 12, 14, 16)),
       "smoke": "warm=64,solo=64,r32=1000"}
META = json.load(open(A["meta"])) if "meta" in A else None
META_PATH = A.get("meta", "")
if KIND == "ph":
    DEF["ph"] = "warm=64,solo=64,ph=%d" % sum(s["count"] for s in META["segments"])
NR = dict(kv.split("=") for kv in A.get("nreq", DEF[KIND]).split(","))
ROLES = [r for r in ("M", "S", "S2", "D", "Mp") if r in A]
FAIL = []


def ck(c, m):
    print(("PASS " if c else "FAIL ") + m)
    if not c:
        FAIL.append(m)


def run(args):
    p = subprocess.run([sys.executable] + args, capture_output=True, text=True)
    return p.returncode, p.stdout


def logtxt(p):
    s = open(p, errors="replace").read().replace("\r", "\n") if os.path.exists(p) else ""
    i = s.find("SIGTERM received")
    return s if i < 0 else s[:i]


def is_x2(arm):
    return arm.startswith("x2")


def is_xpd(arm):
    return arm.startswith("xpd")


def srv_logs(arm):
    if is_x2(arm):
        return {f"i{k}": os.path.join(D, f"{arm}.i{k}.server.log") for k in (0, 1)}
    if is_xpd(arm):
        return {"P": os.path.join(D, f"{arm}.prefill.log"), "D": os.path.join(D, f"{arm}.decode.log")}
    return {"": os.path.join(D, f"{arm}.server.log")}


def view(arm_list, k):
    """dir where instance k of every x2 arm in arm_list appears under the arm's plain file names"""
    T = tempfile.mkdtemp(prefix=f"cmp4_i{k}_")
    for f in os.listdir(D):
        for arm in arm_list:
            if not f.startswith(arm + "."):
                continue
            rest = f[len(arm) + 1:]
            if re.match(r"i\d\.", rest):
                if rest.startswith(f"i{k}."):   # the instance's own file wins over a shared one of the same name (e.g. slo.json)
                    dst = os.path.join(T, f"{arm}.{rest[3:]}")
                    if os.path.lexists(dst):
                        os.unlink(dst)
                    os.symlink(os.path.join(os.path.abspath(D), f), dst)
            elif not rest.startswith("router.") and not os.path.exists(os.path.join(T, f)):
                os.symlink(os.path.join(os.path.abspath(D), f), os.path.join(T, f))
    return T


# ---------------------------------------------------------------- phases / telemetry
PH = []   # (name, t0 epoch, t1 epoch, local start, local end)
if os.path.exists(os.path.join(D, "phases.tsv")):
    for l in open(os.path.join(D, "phases.tsv")):
        x = l.rstrip("\n").split("\t")
        if len(x) >= 5:
            PH.append((x[0], float(x[1]), float(x[2]), x[3], x[4]))
LT = lambda s: dt.datetime.strptime(s[:19], "%Y-%m-%d %H:%M:%S")
GPU = {}   # index -> [(datetime, util, power)]
GORD = []
gp = os.path.join(D, "gpu.csv")
if os.path.exists(gp):
    for l in open(gp, errors="replace"):
        x = [y.strip() for y in l.split(",")]
        if len(x) < 5 or not x[0].isdigit():
            continue
        try:
            t = dt.datetime.strptime(x[1], "%Y/%m/%d %H:%M:%S.%f")
            u = float(x[2].split()[0]); pw = float(x[4].split()[0])
        except (ValueError, IndexError):
            continue
        if x[0] not in GPU:
            GPU[x[0]] = []; GORD.append(x[0])
        GPU[x[0]].append((t, u, pw))
PAIRS = {"g" + "+".join(GORD[:len(GORD) // 2]): GORD[:len(GORD) // 2], "g" + "+".join(GORD[len(GORD) // 2:]): GORD[len(GORD) // 2:]} if len(GORD) >= 2 else {}


def tele(t0, t1):
    """per GPU pair: mean util, mean power, energy J in [t0, t1] (naive local datetimes)"""
    out = {}
    for nm, gs in PAIRS.items():
        us, ps, e = [], [], 0.0
        for g in gs:
            S = [r for r in GPU[g] if t0 <= r[0] <= t1]
            us += [r[1] for r in S]; ps += [r[2] for r in S]
            for a, b in zip(S, S[1:]):
                e += a[2] * (b[0] - a[0]).total_seconds()
        out[nm] = (st.mean(us) if us else float("nan"), st.mean(ps) if ps else float("nan"), e)
    return out


PC, PPREV = [], {}   # per process (jsrv53 'p' lines): [(epoch, router|bench, cores used over the previous ~1 s)]
CC = []   # client CPUs (jsrv53 clicpu.txt): [(epoch, busy share of the busiest client CPU over the previous ~1 s)]
cp_ = os.path.join(D, "clicpu.txt")
if os.path.exists(cp_):
    prev, t = {}, None
    for l in open(cp_, errors="replace"):
        x = l.split()
        if x[:1] == ["t"] and len(x) == 2:
            t = float(x[1]); continue
        if x[:1] == ["p"] and len(x) >= 5 and t is not None:   # per process: p <router|bench> pid utime stime [threads]
            k, pid, ut = x[1], x[2], int(x[3]) + int(x[4])
            if (k, pid) in PPREV and t > PPREV[(k, pid)][0]:
                PC.append((t, k, (ut - PPREV[(k, pid)][1]) / 100 / (t - PPREV[(k, pid)][0]), pid))
            PPREV[(k, pid)] = (t, ut); continue
        if t is None or len(x) < 6 or not x[0].startswith("cpu"):
            continue
        v = list(map(int, x[1:9])); idle = v[3] + v[4]; tot = sum(v)
        if x[0] in prev and tot > prev[x[0]][1]:
            b = 1 - (idle - prev[x[0]][0]) / (tot - prev[x[0]][1])
            if CC and CC[-1][0] == t:
                CC[-1] = (t, max(CC[-1][1], b))
            else:
                CC.append((t, b))
        prev[x[0]] = (idle, tot)


def proccpu(t0, t1):
    """per process kind: (mean, 1-s peak) cores summed over that kind's processes, and the largest 1-s peak of any single process"""
    out = {}
    for k in ("router", "bench"):
        by, one = {}, 0.0
        for t, kk, c, pid in PC:
            if kk == k and t0 <= t <= t1:
                by[round(t)] = by.get(round(t), 0) + c; one = max(one, c)
        if by:
            out[k] = (st.mean(by.values()), max(by.values()), one)
    return out


def clicpu(t0, t1):
    """mean / max over [t0, t1] (epoch) of the busiest client CPU's busy share, %"""
    S = [b for t, b in CC if t0 <= t <= t1]
    return (100 * st.mean(S), 100 * max(S)) if S else None


# ---------------------------------------------------------------- per-request SLO (same definitions as score_multi.py, token mode)
def pct(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(q * len(v)))] if v else float("nan")


def slo_from(ref):
    r = json.load(open(ref))
    tpot = pct([sum(l) / len(l) for l in r["itls"] if l], .5) * 1e3
    pairs = sorted((il, t * 1e3) for il, t in zip(r.get("input_lens", [0] * len(r["ttfts"])), r["ttfts"]) if t)
    xs = sorted(set(p[0] for p in pairs))
    ys = [st.median([t for il, t in pairs if il == L]) for L in xs]

    def ttft_solo(L):
        if len(xs) == 1:
            return ys[0]
        i = bisect.bisect_left(xs, L)
        if i <= 0:
            return ys[0]
        if i >= len(xs):
            return ys[-1]
        return ys[i - 1] + (ys[i] - ys[i - 1]) * (L - xs[i - 1]) / (xs[i] - xs[i - 1])
    return tpot, ttft_solo


def req_flags(j, tpot, ttft_solo, k=3):
    """per request (index kept): (v1 ok, deadline-k ok, output tokens); failed request -> (False, False, 0)"""
    out = []
    il = j.get("input_lens") or [0] * len(j["ttfts"])
    for i, (L, t, l) in enumerate(zip(il, j["ttfts"], j["itls"])):
        if not t or not l:
            out.append((False, False, 0)); continue
        t *= 1e3; l = [x * 1e3 for x in l]
        v1 = t <= 7.5 * ttft_solo(L) and sum(l) / len(l) <= 7.5 * tpot
        dl0 = 7.5 * ttft_solo(L); arr = t; hit = 1 if arr <= dl0 else 0
        for n, g in enumerate(l, 1):
            arr += g; hit += arr <= dl0 + n * k * tpot
        out.append((v1, hit / (len(l) + 1) >= 0.95, (j.get("output_lens") or [len(l) + 1] * len(il))[i]))
    return out


# ---------------------------------------------------------------- validity
print(f"== mg_cmp4 {D} kind {KIND} roles {', '.join(f'{r}={A[r]}' for r in ROLES)}")
for r in ROLES:
    arm = A[r]
    for ph, n in NR.items():
        f = os.path.join(D, f"{arm}.{ph}.json")
        c = json.load(open(f)).get("completed") if os.path.exists(f) else None
        ck(c == int(n), f"[{r}] {ph}: completed {c} / {n}")
    for nm, p in srv_logs(arm).items():
        t = logtxt(p)
        ck(bool(t), f"[{r}{'.' + nm if nm else ''}] server log present")
        for pat in ("Traceback", "] HANG", "RANK MISMATCH", "Errno 98"):
            k = t.count(pat)
            ck(k == 0, f"[{r}{'.' + nm if nm else ''}] '{pat}' lines before SIGTERM: {k}")
    if is_x2(arm) or is_xpd(arm):
        rl = open(os.path.join(D, f"{arm}.router.log"), errors="replace").read() if os.path.exists(os.path.join(D, f"{arm}.router.log")) else ""
        ck(bool(rl), f"[{r}] router log present")
        bad = [l for l in rl.splitlines() if re.search(r"(status|code)\W{0,3}5\d\d\b|Internal Server Error|HTTP/1\.\d\" 5\d\d", l)]
        ck(not bad, f"[{r}] router 5xx lines: {len(bad)} {bad[:2]}")
        rt = [l for l in rl.splitlines() if re.search(r"(?i)retry|retrying|circuit", l) and not re.search(r"(?i)disable", l)]
        print(f"   [{r}] router retry/circuit lines (report): {len(rt)} {rt[:2]}")
    if is_x2(arm) and os.path.exists(os.path.join(D, f"{arm}.solo.json")):
        # round robin + concurrency 1: even solo requests on one instance, odd on the other; the two bs1 decodes must agree
        # (J1 990290: a CPU set straddling NUMA nodes made instance 1 25% slower, TPOT 4.4 vs 3.52 ms)
        js = json.load(open(os.path.join(D, f"{arm}.solo.json")))
        tp = [st.mean(l) * 1e3 if l else None for l in js["itls"]]
        e = [x for x in tp[0::2] if x]; o = [x for x in tp[1::2] if x]
        if e and o:
            a, b = st.median(e), st.median(o)
            ck(abs(a - b) / min(a, b) <= 0.05, f"[{r}] solo bs1 TPOT per instance (even / odd requests) {a:.2f} / {b:.2f} ms within 5%")

# x2 pairs: mg_gate2 / mg_snap per instance
x2arms = [A[r] for r in ROLES if is_x2(A[r])]
M = A["M"]
pds = [A[r] for r in ("S", "S2") if r in A]
for k in (0, 1):
    if not (is_x2(M) and pds):
        break
    T = view(x2arms, k)
    nrs = ",".join(f"{a}={b}" for a, b in NR.items())
    for P in pds:
        rc, out = run([os.path.join(HERE, "mg_gate2.py"), T, M, P, nrs])
        bad = [l for l in out.splitlines() if l.startswith("FAIL")]
        ck(rc == 0, f"[i{k}] mg_gate2 {M[:16]} vs {P[-22:]}: {len(bad)} failed {bad[:4]}")
        rc, out = run([os.path.join(HERE, "mg_snap.py"), T, M, P])
        s1 = [l for l in out.splitlines() if " S1 " in l]
        ck(len(s1) == 2 and all(l.startswith("PASS") for l in s1), f"[i{k}] S1 one agreement per iteration [{P[-22:]}]: {s1}")
        for l in out.splitlines():
            if " S2 " in l:
                print(f"   [i{k}] [{P[-22:]}] {l.strip()} (report only)")
        if "_dcap" in P:
            t = logtxt(os.path.join(D, f"{P}.i{k}.server.log"))
            ck("grids capped" in t, f"[i{k}] [{P[-22:]}] D CA grid cap effect line present ({t.count('grids capped')})")
            ck("NCCL_MAX_CTAS set by environment to" in t, f"[i{k}] [{P[-22:]}] 'NCCL_MAX_CTAS set by environment' line present")
            pca = re.findall(r"group use: thread \S+ P-flag \S+ group pdmux_prefill_tp\S* op all_reduce backend ca ", t)
            ck(not pca, f"[i{k}] [{P[-22:]}] prefill group never on the ca backend ({len(pca)} lines)")
# balance
for r in ROLES:
    arm = A[r]
    if not is_x2(arm):
        continue
    nl = []
    for k in (0, 1):
        L = []
        for l in open(os.path.join(D, f"{arm}.i{k}.server.log"), errors="replace") if os.path.exists(os.path.join(D, f"{arm}.i{k}.server.log")) else []:
            m = re.match(r"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) TP0\] Prefill batch, #new-seq: (\d+)", l)
            if m:
                L.append((m.group(1), int(m.group(2))))
        nl.append(L)
    for nm, _, _, l0, l1 in PH:
        if not nm.startswith(arm + ".") or not re.search(r"\.(r[0-9.]+|ph)$", nm):
            continue
        n = [sum(c for t, c in L if l0 <= t <= l1) for L in nl]
        m_ = sum(n) / 2
        ck(m_ > 0 and abs(n[0] - n[1]) / m_ <= 0.05, f"[{r}] balance {nm.split('.')[-1]}: new-seq i0 {n[0]} i1 {n[1]} ({(abs(n[0] - n[1]) / m_ * 100) if m_ else float('nan'):.1f}%)")
# D checks
if "D" in A:
    arm = A["D"]
    P, Dd = logtxt(os.path.join(D, f"{arm}.prefill.log")), logtxt(os.path.join(D, f"{arm}.decode.log"))
    for nm, t in (("prefill", P), ("decode", Dd)):
        ck("NIXL KVManager initialized with backend: UCX" in t, f"[D.{nm}] NIXL UCX backend initialised")
        ck(not re.search(r"\[vp_tp2 r\d\] router installed|\[vp_pdmux\]", t), f"[D.{nm}] hook inert under disagg (no router install / pdmux lines)")
        er = [l for l in t.splitlines() if re.search(r"KVTransferError|(?i:transfer failed|failed to transfer)|KVPoll\.Failed", l)]
        ck(not er, f"[D.{nm}] KV-transfer error lines: {len(er)} {er[:2]}")
        m = re.findall(r"max_total_num_tokens=(\d+).*?max_running_requests=(\d+)", t)
        print(f"   [D.{nm}] max_total_num_tokens / max_running_requests: {m[:1]}")
    proto = [l for l in (P + "\n" + Dd).splitlines() if re.search(r"cuda_ipc|cuda_copy|rc_mlx5|rc_verbs|dc_mlx5|ud_mlx5", l)]
    ck(any("cuda_ipc" in l for l in proto), f"[D] UCX protocol info shows cuda_ipc ({len(proto)} protocol lines)")
    for l in sorted(set(proto))[:8]:
        print(f"   [D] ucx: {l.strip()[:200]}")
    try:   # report only (registered J0 item 6): solo texts of D vs M (cross-GPU, other chunk size: numerics may legitimately differ)
        ta = json.load(open(os.path.join(D, f"{arm}.solo.json"))).get("generated_texts") or []
        tb = json.load(open(os.path.join(D, f"{M}.solo.json"))).get("generated_texts") or []
        print(f"   [D] solo texts identical to M: {sum(x == y for x, y in zip(ta, tb))} / {min(len(ta), len(tb))} (report only)")
    except Exception as e:
        print(f"   [D] solo text comparison unavailable: {e}")
    for side, want in (("P", 0), ("D", int(A.get("tp", 2)))):
        f = os.path.join(D, f"{arm}.{side}.server_info.json")
        try:
            v = json.load(open(f)).get("base_gpu_id")
        except Exception:
            v = None
        ck(v == want, f"[D.{side}] server_info base_gpu_id {v} (expected {want})")

# ---------------------------------------------------------------- report
ref = os.path.join(D, f"{M}.solo.json")
if not os.path.exists(ref):
    ck(False, f"reference solo {ref} present")
else:
    tpot, tts = slo_from(ref)
    print(f"\n== report (SLO = {M} solo: T_iter {tpot:.2f} ms)")
    if KIND != "ph":
        args = [os.path.join(HERE, "score_multi.py"), ref] + [f"{r}={os.path.join(D, A[r])}.r[0-9]*.json" for r in ROLES]
        rc, out = run(args)
        keep = False
        for l in out.splitlines():
            if l.startswith("#"):
                keep = bool(re.search(r"v1 tight|deadline k=3", l))
                if keep:
                    print("   " + l)
                continue
            if keep:
                m = re.match(r"\|\s*(\w+)\s*\|\s*([^|]+?)\s*\|\s*([^|]+?)\s*\|", l)
                if m and m.group(1) in ROLES:
                    pg = lambda v: (re.sub(r"[0-9.]+", lambda q: f"{float(q.group()) / NG:.2f}", v))
                    print(f"   | {m.group(1)} | {m.group(2)} | {m.group(3)} | per GPU {pg(m.group(2))} / {pg(m.group(3))} |")
                elif l.strip():
                    print("   " + l)
    rows = []
    for r in ROLES:
        for f in sorted(glob.glob(os.path.join(D, f"{A[r]}.r[0-9]*.json")) + glob.glob(os.path.join(D, f"{A[r]}.ph.json")),
                        key=lambda p: float(re.search(r"\.r([0-9.]+)\.json$", p).group(1)) if re.search(r"\.r([0-9.]+)\.json$", p) else 1e9):
            j = json.load(open(f))
            ph = os.path.basename(f)[len(A[r]) + 1:-5]
            fl = req_flags(j, tpot, tts)
            w = [p for p in PH if p[0] == f"{A[r]}.{ph}"]
            tl = tele(LT(w[0][3]), LT(w[0][4])) if w and PAIRS else {}
            good = sum(o for v, _, o in fl if v)
            ej = sum(v[2] for v in tl.values())
            # the bench window also holds the client's start-up (dataset tokenisation, ~15-20 s at 100% of one CPU) and its
            # post-processing; the arrival period is the last `duration` seconds before a ~3 s tail (J0 990156)
            # multi-client (merge_clients.py, 9.5): the arrival period is exactly [t0, t0 + duration] (t0 = common start, duration
            # to the last client's end); the w1 - 3 tail rule would take in the clients' post-run output tokenisation (991140:
            # 4 clients x 0.98 core in the 2 s after the last request, outside the arrival process)
            aw = (j["t0"], j["t0"] + j["duration"]) if ("t0" in j and j.get("duration")) else \
                ((w[0][2] - 3 - j.get("duration", 0), w[0][2] - 3) if (w and j.get("duration")) else None)
            cc = clicpu(*aw) if aw else None
            pcs = proccpu(*aw) if aw else {}
            if pcs:
                print(f"   [{r}] {ph}: cores used (mean / 1-s peak / single-process peak) " + ", ".join(f"{k} {a:.2f} / {b:.2f} / {c:.2f}" for k, (a, b, c) in pcs.items()))
                if "bench" in pcs:   # every bench_serving client is one asyncio thread: its own 1-s peak must stay under one core
                    ck(pcs["bench"][2] < 0.95, f"[{r}] {ph}: each bench client process peak {pcs['bench'][2]:.2f} core (< 0.95)")
            if j.get("clients"):
                print(f"   [{r}] {ph}: {len(j['clients'])} clients, send lateness max {1e3 * j.get('lateness_max_s', 0):.1f} ms, "
                      f"late start max {1e3 * max((c.get('late_start') or 0) for c in j['clients']):.1f} ms")
                ck(all((c.get("late_start") or 0) <= 0 for c in j["clients"]), f"[{r}] {ph}: every client ready before its first arrival time")
            if cc:
                ck(cc[1] < 95, f"[{r}] {ph}: client CPU busiest mean {cc[0]:.0f}% max {cc[1]:.0f}% (< 95% at peak; else the client limits the arrival process)")
            rows.append((r, ph, j.get("median_ttft_ms"), j.get("p90_ttft_ms"), j.get("median_tpot_ms"), j.get("p99_itl_ms"),
                         sum(v for v, _, _ in fl) / max(1, len(fl)), sum(d for _, d, _ in fl) / max(1, len(fl)), tl, ej / good if (good and tl) else float("nan"), cc))
    print("\n   | arm | phase | TTFT p50 / p90 ms | TPOT p50 ms | P99 ITL ms | v1 att | k=3 att | " + " | ".join(f"{p} util % / W" for p in PAIRS) + " | J per v1-good token | client CPU % mean / max |")
    for r, ph, a, b, c, d, v1, k3, tl, jg, cc in rows:
        f = lambda x: f"{x:.1f}" if isinstance(x, (int, float)) else "-"
        print(f"   | {r} | {ph} | {f(a)} / {f(b)} | {f(c)} | {f(d)} | {v1:.3f} | {k3:.3f} | "
              + " | ".join(f"{tl[p][0]:.0f} / {tl[p][1]:.0f}" if p in tl else "-" for p in PAIRS) + f" | {jg:.3f} | " + (f"{cc[0]:.0f} / {cc[1]:.0f}" if cc else "-") + " |")
    if KIND == "ph" and META:
        print("\n   phase-shift trace, per segment (index ranges from ph_meta; second half = later half of the segment's requests; "
              "telemetry on nominal windows)")
        for r in ROLES:
            f = os.path.join(D, f"{A[r]}.ph.json")
            if not os.path.exists(f):
                continue
            jph = json.load(open(f))
            fl = req_flags(jph, tpot, tts)
            w = [p for p in PH if p[0] == f"{A[r]}.ph"]
            # multi-client replay (merge_clients.py): windows from the common start t0 and the trace's own arrival times;
            # else (single client) the bench window start + nominal segment lengths
            tf = os.path.join(os.path.dirname(META_PATH), "ph_times.json") if META_PATH else ""
            TT = json.load(open(tf)) if ("t0" in jph and os.path.exists(tf)) else None
            t0 = dt.datetime.fromtimestamp(jph["t0"]) if TT else (LT(w[0][3]) if w else None)
            acc = 0.0
            for sg in META["segments"]:
                a, n = sg["first"], sg["count"]
                F = fl[a:a + n]; H = fl[a + n // 2:a + n]
                if TT:
                    s0, s1 = t0 + dt.timedelta(seconds=TT[a]), t0 + dt.timedelta(seconds=TT[min(a + n, len(TT) - 1)])
                else:
                    s0 = t0 + dt.timedelta(seconds=acc) if t0 else None
                    acc += n / sg["rate"]
                    s1 = t0 + dt.timedelta(seconds=acc) if t0 else None
                tl = tele(s0, s1) if t0 and PAIRS else {}
                print(f"   [{r}] seg {sg['seg']} {sg['phase']} r{sg['rate']:g} n{n}: v1 {sum(v for v, _, _ in F) / n:.3f} (2nd half "
                      f"{sum(v for v, _, _ in H) / max(1, len(H)):.3f}), k=3 {sum(d for _, d, _ in F) / n:.3f} (2nd half "
                      f"{sum(d for _, d, _ in H) / max(1, len(H)):.3f}); " + ", ".join(f"{p} {tl[p][0]:.0f}% {tl[p][1]:.0f} W" for p in tl))
            print(f"   [{r}] whole trace: v1 {sum(v for v, _, _ in fl) / len(fl):.3f}, k=3 {sum(d for _, d, _ in fl) / len(fl):.3f}")
print(f"\nCMP4 VALIDITY {'PASS' if not FAIL else 'FAIL'} {len(FAIL)} failed")
sys.exit(1 if FAIL else 0)
