"""a0_pdprio_ttft.py -- split pd_prio TTFT into queueing vs prefill service time, from existing A0 logs only.

Why this works: in the pd_prio arm (pyhook7 VP_PDMUX_ASYNC=1 VP_PDMUX_PRIO=1) at most ONE prefill batch is in flight;
the next prefill batch is formed only after the previous one has merged. SGLang logs every prefill batch with
'#new-token' and 'input throughput (token/s)' = #new-token / (time since the previous prefill batch was formed)
(metrics_reporter.report_prefill_stats), so gap_k = #new-token_k / thr_k is the time between consecutive prefill
launches at sub-ms resolution. When the waiting queue was non-empty right after batch k-1 was formed
('#queue-req' > 0 on line k-1), batch k is formed as soon as k-1 finishes: gap_k = service time of batch k-1
(+ scheduler loop latency). That gives the prefill service time UNDER LOAD (decode running at high priority on the
same SMs). The service time WITHOUT decode is the prefill time from the solo run (TTFT_solo, which also holds a few ms
of HTTP/tokenize overhead -- an upper bound on the bare prefill).

Per rate point (server-log segments are split on idle gaps > 3 s: startup warmup, bench warmup, solo, then the rates):
  S_load   = mean service time of a 1-sequence prefill batch that ran back-to-back (previous batch had 1 seq and a queue)
  rho      = fraction of wall time a prefill is in flight ~ sum(service) / span  (busy fraction of the single slot)
  TTFT     = measured (bench JSON, middle 80% of requests)
  wait     = TTFT_mean - S_load (wait before the own prefill batch starts, incl. sharing a batch; includes HTTP)
  S-P0     = S_load - P0, P0 = TTFT_solo (prefill alone, incl. a few ms HTTP/tokenize) -> extra service time beside decode
  CPU/call = run_batch CPU time per prefill call from the pyhook7 ctl.csv (whole run): launch cost of the eager prefill
  chunk solo = TTFT_solo of the chunk8192 arm of the same TAG (prefill via the breakable prefill CUDA graph)
usage: python3 a0_pdprio_ttft.py results/a0
"""
import os, sys, re, glob, json, statistics, datetime

PF = re.compile(r"\[(\S+ \S+)\] Prefill batch, #new-seq: (\d+), #new-token: (\d+),.*?#running-req: (\d+), #queue-req: (\d+),"
                r".*input throughput \(token/s\): ([\d.]+)")
DB = re.compile(r"\[(\S+ \S+)\] Decode batch")


def segments(log):
    ev = []
    for l in open(log, errors="replace"):
        m = PF.match(l)
        if m:
            ev.append((datetime.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S"), "P",
                       int(m.group(2)), int(m.group(3)), int(m.group(4)), int(m.group(5)), float(m.group(6))))
            continue
        m = DB.match(l)
        if m:
            ev.append((datetime.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S"), "D"))
    segs = [[]]
    for a, b in zip([None] + ev, ev):
        if a is not None and (b[0] - a[0]).total_seconds() > 3:
            segs.append([])
        segs[-1].append(b)
    return [[e for e in s if e[1] == "P"] for s in segs]


def q(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, int(len(v) * p))] if v else float("nan")


def analyse(d, arm="pdprio"):
    rates = sorted((float(re.search(r"\.r([\d.]+)\.json$", f).group(1)) for f in glob.glob(f"{d}/{arm}.r*.json")))
    segs = [s for s in segments(f"{d}/{arm}.server.log") if s]
    # leading segments: SGLang's own startup warmup (2 tiny batches), the bench warmup (64 requests sent at once,
    # ~10 batches), the solo run (64 one-sequence batches); then one segment per rate in grid order
    si = next((i for i, s in enumerate(segs) if len(s) >= 60 and all(e[2] == 1 for e in s)), None)
    if si is None or len(segs) < si + 1 + len(rates):
        return None, f"{d}: {len(segs)} segments for {len(rates)} rates (solo segment {si})"
    solo = json.load(open(f"{d}/{arm}.solo.json"))
    p0 = statistics.median([t for t in solo["ttfts"] if t])
    rows = []
    for rate, s in zip(rates, segs[si + 1:si + 1 + len(rates)]):
        lo, hi = int(len(s) * .1), int(len(s) * .9)
        s = s[lo:hi]
        gaps = [e[3] / e[6] for e in s if e[6] > 0]
        # service time of 1-sequence batches only (no per-seq normalisation): previous batch had 1 seq and a waiting queue
        b2b = [s[k][3] / s[k][6] for k in range(1, len(s)) if s[k - 1][5] > 0 and s[k - 1][2] == 1 and s[k][6] > 0]
        b2b_batch = [s[k][3] / s[k][6] for k in range(1, len(s)) if s[k - 1][5] > 0 and s[k][6] > 0]
        nseq = [e[2] for e in s]
        qlen = [e[5] for e in s]
        run = [e[4] for e in s]
        bj = json.load(open(f"{d}/{arm}.r{rate:g}.json"))
        tt = bj["ttfts"]; n = len(tt)
        tk = [t for t in tt[int(n * .1):int(n * .9)] if t]
        sl = statistics.mean(b2b) if b2b else float("nan")
        rows.append(dict(rate=rate, nb=len(s), seq_per_batch=statistics.mean(nseq), frac_b2b=len(b2b) / max(1, len(s) - 1),
                         S_load=sl, S_load_p90=q(b2b, .9), S_batch=statistics.mean(b2b_batch) if b2b_batch else float("nan"),
                         gap_mean=statistics.mean(gaps) if gaps else float("nan"),
                         rho=min(1.0, (statistics.mean(b2b_batch) if b2b_batch else 0) / statistics.mean(gaps)) if gaps else float("nan"),
                         q_mean=statistics.mean(qlen), q_max=max(qlen), run_mean=statistics.mean(run),
                         ttft_mean=statistics.mean(tk), ttft_p50=q(tk, .5), ttft_p99=q(tk, .99), p0=p0))
    return rows, None


def main(root):
    for d in sorted(glob.glob(f"{root}/*")):
        if not os.path.exists(f"{d}/pdprio.server.log"):
            continue
        rows, err = analyse(d)
        node = ""
        o = glob.glob(f"{d}/*.out")
        if o:
            m = re.search(r"== node (\S+)", open(o[0]).read()); node = m.group(1).replace("25a-", "") if m else ""
        print(f"\n### {os.path.basename(d)} ({node})")
        if err:
            print("skip:", err); continue
        import csv
        cr = list(csv.DictReader(open(f"{d}/pdprio.ctl.csv")))
        cpu = [float(x["pf_cpu_ms_per_s"]) * 0.5 / int(x["n_pf"]) for x in cr if int(x["n_pf"]) > 0]
        tag = os.path.basename(d).split("_")[0]
        cs = [f for f in glob.glob(f"{root}/{tag}_*/chunk8192.solo.json") + glob.glob(f"{root}/{tag}_*/chunk4096.solo.json")]
        csolo = statistics.median([t for t in json.load(open(cs[0]))["ttfts"] if t]) * 1e3 if cs else float("nan")
        print(f"P0 = pd_prio TTFT_solo median {rows[0]['p0']*1e3:.1f} ms; chunk solo ({os.path.basename(cs[0]) if cs else '-'}) {csolo:.1f} ms; "
              f"prefill run_batch CPU per call p50 {statistics.median(cpu):.0f} ms (p10 {sorted(cpu)[len(cpu)//10]:.0f}, p90 {sorted(cpu)[len(cpu)*9//10]:.0f})")
        print("| rate | batches | seq/batch | back-to-back | S_load 1-seq mean / p90 (ms) | busy ρ | queue-req mean / max | running mean "
              "| TTFT mean / p50 / p99 (ms) | wait = TTFT−S | S−P0 |")
        print("|--:|--:|--:|--:|--|--:|--|--:|--|--:|--:|")
        for r in rows:
            print(f"| {r['rate']:g} | {r['nb']} | {r['seq_per_batch']:.2f} | {r['frac_b2b']*100:.0f}% | {r['S_load']*1e3:.0f} / {r['S_load_p90']*1e3:.0f} "
                  f"| {r['rho']:.2f} | {r['q_mean']:.1f} / {r['q_max']} | {r['run_mean']:.0f} | {r['ttft_mean']*1e3:.0f} / {r['ttft_p50']*1e3:.0f} / {r['ttft_p99']*1e3:.0f} "
                  f"| {(r['ttft_mean']-r['S_load'])*1e3:.0f} | {(r['S_load']-r['p0'])*1e3:+.0f} |")


if __name__ == "__main__":
    main(sys.argv[1])
