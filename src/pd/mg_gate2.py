"""Multi-GPU P2 gate 2 checker (pd/MULTIGPU_P2_DESIGN.md section 5, conditions 1-7) + report-only numbers.
usage: python3 mg_gate2.py <result dir> <mixed arm> <pdgo arm> [nreq_by_phase e.g. warm=64,solo=16,r3.5=300]
Exit 0 = all conditions hold. Reads <arm>.server.log, <arm>.<phase>.json, <arm>.r<k>.{steps.csv,pf.csv,agree.jsonl}, server_info.
"""
import glob
import json
import os
import re
import statistics as st
import sys

D, MIX, PDG = sys.argv[1], sys.argv[2], sys.argv[3]
NR = dict(kv.split("=") for kv in (sys.argv[4] if len(sys.argv) > 4 else "warm=64,solo=16,r3.5=300").split(","))
FAIL = []


def ck(c, msg):
    print(("PASS " if c else "FAIL ") + msg)
    if not c:
        FAIL.append(msg)


def log(arm):
    p = os.path.join(D, arm + ".server.log")
    return open(p, errors="replace").read().replace("\r", "\n") if os.path.exists(p) else ""


def csv(p):
    if not os.path.exists(p):
        return None
    L = open(p).read().strip().split("\n")
    h = L[0].split(",")
    return [dict(zip(h, x.split(","))) for x in L[1:] if x]


for arm in (MIX, PDG):
    lg = log(arm)
    ck(bool(lg), f"[{arm}] server log present")
    # 1
    for ph, n in NR.items():
        f = os.path.join(D, f"{arm}.{ph}.json")
        c = json.load(open(f)).get("completed") if os.path.exists(f) else None
        ck(c == int(n), f"1 [{arm}] {ph}: completed {c} / {n}")
    # 2
    for pat in ("Traceback", "HANG", "RANK MISMATCH", "FLAG:", "CROSS"):
        k = len(re.findall(re.escape(pat), lg))
        ck(k == 0, f"2 [{arm}] '{pat}' lines: {k}")
    # 7
    si = os.path.join(D, arm + ".server_info.json")
    v = None
    try:
        d = json.load(open(si))
        v = d.get("enable_flashinfer_allreduce_fusion", None)
    except Exception:
        pass
    ck(not v, f"7 [{arm}] enable_flashinfer_allreduce_fusion = {v}")

lg = log(PDG)
# 3
inst = re.findall(r"\[vp_tp2 r(\d)\] router installed: (\[[^\]]*\])", lg)
ck(sorted(r for r, _ in inst) == ["0", "1"] and all(a == "['_TP', '_ATTN_TP', '_MOE_TP', '_MOE_EP']" for _, a in inst),
   f"3 [pdgo] router installed on both ranks: {inst}")
ck(len(re.findall(r"router not installed", log(MIX))) == 2, "3 [mixed] router not installed on both ranks")
# 4
use = re.findall(r"\[vp_tp2p r(\d)\] group use: thread (\S+) P-flag (\S+) group (\S+) op (\S+) backend (\S+) size (\S+) capturing (\S+)", lg)
bad = []
nworker = 0
for r, th, p, g, op, be, sz, cap in use:
    isP = g.startswith("pdmux_prefill_tp")
    if th == "worker":
        nworker += 1
        if not (p == "True" and isP):
            bad.append((r, th, p, g, op))
    elif th == "main":
        if p == "True" and not (isP and cap == "True"):
            bad.append((r, th, p, g, op, cap))
        if p == "False" and isP:
            bad.append((r, th, p, g, op))
    else:
        bad.append((r, th, p, g, op))
ck(not bad, f"4 [pdgo] thread/flag/group combinations consistent ({len(use)} combos, worker {nworker}); bad {bad[:5]}")
ck(nworker > 0, "4 [pdgo] the prefill worker thread issued collectives")
ca_small = [u for u in use if u[3].startswith("tp:") and u[6] == "<=1MB" and u[4] == "all_reduce"]
ck(bool(ca_small) and all(u[5] == "ca" for u in ca_small), f"4 [pdgo] decode-group all-reduce <=1MB backends {sorted(set(u[5] for u in ca_small))}")
big = [u for u in use if u[3].startswith("pdmux_prefill_tp") and u[6] == ">8MB" and u[4] == "all_reduce"]
ck(bool(big) and all("nccl" in u[5] or u[5] == "_all_reduce_in_place" for u in big),
   f"4 [pdgo] prefill-group all-reduce >8MB backends {sorted(set(u[5] for u in big))}")
# 5
for arm in (MIX, PDG):
    lgx = log(arm)
    chk = {}
    for r, n in re.findall(r"\[vp_tp2p r(\d)\] cost:.*?checks=(\d+)", lgx):
        chk[r] = int(n)
    ck(all(chk.get(r, 0) >= 10 for r in "01"), f"5 [{arm}] online rank checks per rank {chk} (>= 10), mismatches 0 (cond 2)")
    s0, s1 = csv(os.path.join(D, f"{arm}.r0.steps.csv")), csv(os.path.join(D, f"{arm}.r1.steps.csv"))
    if s0 is None or s1 is None:
        ck(False, f"5 [{arm}] steps.csv of both ranks present"); continue
    a = [(x["idx"], x["bs"]) for x in s0 if x["kind"] == "dec"]; b = [(x["idx"], x["bs"]) for x in s1 if x["kind"] == "dec"]
    m = min(len(a), len(b))
    ck(m > 0 and a[:m] == b[:m] and abs(len(a) - len(b)) <= 2, f"5 [{arm}] decode step (idx, bs) sequences identical ({len(a)} / {len(b)} rows)")
    p0, p1 = csv(os.path.join(D, f"{arm}.r0.pf.csv")), csv(os.path.join(D, f"{arm}.r1.pf.csv"))
    if arm == PDG:
        if p0 is None or p1 is None:
            ck(False, f"5 [{arm}] pf.csv of both ranks present")
        else:
            a = [(x["bs"], x["crc"]) for x in p0]; b = [(x["bs"], x["crc"]) for x in p1]
            ck(a == b and len(a) > 0, f"5 [{arm}] prefill-worker batch (bs, crc) sequences identical ({len(a)} / {len(b)})")
# 6
g = [int(x) for x in re.findall(r"\[vp_pgraph\] prefill calls: graph (\d+)", lg)]
ck(bool(g) and max(g) > 0, f"6 [pdgo] prefill graph used (max graph calls {max(g) if g else None})")
sm = re.findall(r"sm_counts \(prefill_sm, decode_sm\): (\[[^\]]*\]|\S+)", lg)
ck(len(sm) >= 2 and all("68, 64" in x for x in sm), f"6 [pdgo] green ctx 68/64 on both ranks: {sm}")

print("\n== report only")
for arm in (MIX, PDG):
    for r in "01":
        s = csv(os.path.join(D, f"{arm}.r{r}.steps.csv")) or []
        dec = [float(x["gpu_ms"]) for x in s if x["kind"] == "dec"]
        pr0 = [float(x["gpu_ms"]) * 1e3 for x in s if x["kind"] == "probe" and x["pf_inflight"] == "0"]
        pr1 = [float(x["gpu_ms"]) * 1e3 for x in s if x["kind"] == "probe" and x["pf_inflight"] != "0"]
        md = lambda v: f"{st.median(v):.1f}" if v else "-"
        print(f"{arm} r{r}: decode steps {len(dec)}, gpu ms p50 {md(dec)}; D probe us p50 no-P {md(pr0)} (n {len(pr0)}) P-in-flight {md(pr1)} (n {len(pr1)})")
        f = os.path.join(D, f"{arm}.r{r}.agree.jsonl")
        if os.path.exists(f):
            R = [json.loads(l) for l in open(f) if l.strip()]
            R = [x for x in R if x.get("iters")]
            if R:
                tot = sum(x["agree_us_total"] for x in R); it = sum(x["iters"] for x in R); nd = sum(x["dec_steps"] for x in R)
                print(f"   agreement: {it} iterations, {tot / it:.1f} us/iter mean, calls/iter {st.mean(x['calls_per_iter'] for x in R):.2f}, "
                      f"per decode step {tot / max(1, nd):.1f} us; share of decode step interval (window means) "
                      f"{st.median(x['agree_share_of_dec_step'] for x in R if 'agree_share_of_dec_step' in x):.3%}")
print("\nGATE2", "FAIL" if FAIL else "PASS", len(FAIL), "failed")
sys.exit(1 if FAIL else 0)
