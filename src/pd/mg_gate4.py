"""P2 gate 4 validity + report (pd/MULTIGPU_P2_DESIGN.md sections 5 / 21).
usage: python3 mg_gate4.py <dir with mgg4{a,c}1_<job>_{A,B}> <job>
Per workload (a: 8..32 x 1000, c: 2..8 x 600), slot A + slot B files are linked into one scratch dir and checked with
mg_gate2.py (mixed vs pdgo, mixed vs green ctx) and mg_snap.py S1; the fusion reference arm gets completion / clean-log checks
and must show "FlashInfer AllReduce Fusion enabled". Validity: every check passes (S2 solo identity across slots is report only).
Report: score_multi v1 / deadline k=3 per workload (SLO = TP2 mixed's own solo of that workload), E5 D probe increment,
E7 per-rank GPU step time difference, agreement share and wait decomposition (peer_late / post) per rank.
"""
import json
import os
import re
import statistics as st
import subprocess
import sys
import tempfile

B, J = sys.argv[1], sys.argv[2]
HERE = os.path.dirname(os.path.abspath(__file__))
MIX, FUS = "mixed4096_p256", "mixed4096_p256_fuse"
PDG = "pdpriogo_p256_v3_kE_kL_kI_kV4096_kO_kX4_kC"
# v3 (section 41): optional argv[3] = the PRIO arm name (e.g. ..._kC_cg1 = PRIO + NCCL_CGA_CLUSTER_SIZE=1); when given, PRIO is
# a candidate again and its checks count toward validity (in v2 they were report only because of the known hang).
PRIO_STRICT = len(sys.argv) > 3
if PRIO_STRICT:
    PDG = sys.argv[3]
GC = "pdspread40go_p256_v3_kE_kL_kI_kV4096_kO_kX4_kC"
WL = {"a": ("8 12 16 20 24 28 32", 1000), "c": ("2 3 4 5 6 7 8", 600)}
FAIL = []


def ck(c, m):
    print(("PASS " if c else "FAIL ") + m)
    if not c:
        FAIL.append(m)


def run(args):
    p = subprocess.run([sys.executable] + args, capture_output=True, text=True)
    return p.returncode, p.stdout


def csvrows(p):
    if not os.path.exists(p):
        return []
    L = open(p).read().strip().split("\n")
    h = L[0].split(",")
    return [dict(zip(h, x.split(","))) for x in L[1:] if x]


for wl, (rates, n) in WL.items():
    print(f"\n######## workload ({wl})")
    dA, dB = os.path.join(B, f"mgg4{wl}1_{J}_A"), os.path.join(B, f"mgg4{wl}1_{J}_B")
    T = tempfile.mkdtemp(prefix=f"g4{wl}_")
    for d in (dA, dB):
        for f in os.listdir(d) if os.path.isdir(d) else []:
            if not os.path.exists(os.path.join(T, f)):
                os.symlink(os.path.join(os.path.abspath(d), f), os.path.join(T, f))
    nr = "warm=64,solo=64," + ",".join(f"r{r}={n}" for r in rates.split())
    for arm in (GC, PDG):   # v2 (section 24): PRIO pdgo is a reference arm (known TP2 hang at high load) -> its checks are report only
        ckk = ck if (arm == GC or PRIO_STRICT) else (lambda c, m: print(("ok   " if c else "REF-FAIL ") + m))
        rc, out = run([os.path.join(HERE, "mg_gate2.py"), T, MIX, arm, nr])
        bad = [l for l in out.splitlines() if l.startswith("FAIL")]
        ckk(rc == 0, f"({wl}) mg_gate2 mixed vs {arm[:12]}: {len(bad)} failed {bad[:4]}")
        rc, out = run([os.path.join(HERE, "mg_snap.py"), T, MIX, arm])
        s1 = [l for l in out.splitlines() if " S1 " in l]
        ckk(len(s1) == 2 and all(l.startswith("PASS") for l in s1), f"({wl}) S1 one agreement per iteration [{arm[:12]}]: {s1}")
        s2 = [l for l in out.splitlines() if " S2 " in l]
        print(f"   report ({wl}) S2 solo text vs mixed (other slot / GPU pair): {s2}")
        for l in out.splitlines():
            if "report [" in l:
                print(f"   ({wl}) [{arm[:12]}] {l.strip()}")
    rc, out = run([os.path.join(HERE, "mg_gc.py"), T, GC])
    for l in out.splitlines():
        if l.startswith(("PASS G1", "FAIL G1", "PASS G2", "FAIL G2")):
            ck(l.startswith("PASS"), f"({wl}) {l[5:]}")
        elif l.startswith("r") and "peer_late" in l:
            print(f"   ({wl}) [green ctx] {l}")
    # fusion reference arm
    lg = open(os.path.join(T, f"{FUS}.server.log"), errors="replace").read().replace("\r", "\n") if os.path.exists(os.path.join(T, f"{FUS}.server.log")) else ""
    lg = lg[:lg.find("SIGTERM received")] if "SIGTERM received" in lg else lg   # post-hoc fix (section 25): pre-shutdown log only
    for ph in nr.split(","):
        k, v = ph.split("=")
        f = os.path.join(T, f"{FUS}.{k}.json")
        c = json.load(open(f)).get("completed") if os.path.exists(f) else None
        ck(c == int(v), f"({wl}) [fuse] {k}: completed {c} / {v}")
    for pat in ("Traceback", "HANG", "RANK MISMATCH"):
        ck(pat not in lg, f"({wl}) [fuse] no '{pat}'")
    ck("FlashInfer AllReduce Fusion enabled" in lg, f"({wl}) [fuse] fusion actually enabled")
    # E5 / E7 / wait decomposition (report)
    for arm in (MIX, FUS, PDG, GC):
        S = [csvrows(os.path.join(T, f"{arm}.r{r}.steps.csv")) for r in "01"]
        pr0 = [float(x["gpu_ms"]) * 1e3 for x in S[0] if x.get("kind") == "probe" and x.get("pf_inflight") == "0"]
        pr1 = [float(x["gpu_ms"]) * 1e3 for x in S[0] if x.get("kind") == "probe" and x.get("pf_inflight") not in (None, "0")]
        d0 = {x["idx"]: float(x["gpu_ms"]) for x in S[0] if x.get("kind") == "dec"}
        rel = [abs(d0[x["idx"]] - float(x["gpu_ms"])) / max(1e-9, (d0[x["idx"]] + float(x["gpu_ms"])) / 2)
               for x in S[1] if x.get("kind") == "dec" and x["idx"] in d0]
        md = lambda v: f"{st.median(v):.1f}" if v else "-"
        e5 = f"{st.median(pr1) - st.median(pr0):+.1f} us" if pr0 and pr1 else "-"
        print(f"   ({wl}) [{arm[:14]}] E5 D probe p50 no-P {md(pr0)} (n {len(pr0)}) P {md(pr1)} (n {len(pr1)}) incr {e5}; "
              f"E7 |r0-r1| GPU step p50 {st.median(rel) * 100 if rel else float('nan'):.2f}% p90 "
              f"{sorted(rel)[int(0.9 * len(rel))] * 100 if rel else float('nan'):.2f}% ({len(rel)} steps)")
        if arm in (PDG, GC):
            (ck if (arm == GC or PRIO_STRICT) else (lambda c, m: print(("ok   " if c else "REF-FAIL ") + m)))(len(pr0) >= 30 and len(pr1) >= 30, f"({wl}) [{arm[:12]}] D probe >=30 with and without P ({len(pr0)} / {len(pr1)})")
            for r in "01":
                f = os.path.join(T, f"{arm}.r{r}.agree.jsonl")
                R = [json.loads(l) for l in open(f) if l.strip()] if os.path.exists(f) else []
                R = [x for x in R if x.get("wd_n")]
                L = [x for x in R if x.get("dec_steps", 0) > 1 and x["iters"] <= 2 * x["dec_steps"]]
                for nm, Q in (("all", R), ("loaded", L)):
                    if not Q:
                        continue
                    nn = sum(x["wd_n"] for x in Q); nd = sum(x["dec_steps"] for x in Q)
                    td = sum(x["dec_steps"] * x["dec_step_us_mean"] for x in Q if x["dec_steps"] > 1)
                    ag = sum(x["agree_us_total"] for x in Q)
                    print(f"      r{r} {nm} ({len(Q)} win): agree/step {ag / max(1, nd):.0f} us = {ag / td:.2%} of step (E6); "
                          f"per agreement peer_late {sum(x['peer_late_us_total'] for x in Q) / nn:.0f} us + post "
                          f"{sum(x['post_us_total'] for x in Q) / nn:.0f} us; this rank last "
                          f"{sum(x['last_arrival_share'] * x['wd_n'] for x in Q) / nn:.2f}")
    # score
    ref = os.path.join(T, f"{MIX}.solo.json")
    args = [os.path.join(HERE, "score_multi.py"), ref] + [f"{lb}={os.path.join(T, a)}.r[0-9]*.json" for lb, a in (("mixed", MIX), ("mixed+fusion", FUS), ("pdgo", PDG), ("greenctx40", GC))]
    rc, out = run(args)
    keep = False
    for l in out.splitlines():
        if re.match(r"^#+ ", l) or l.startswith("**"):
            keep = bool(re.search(r"v1|deadline k=3", l))
        if keep:
            print("   " + l)
print(f"\nGATE4 VALIDITY {'PASS' if not FAIL else 'FAIL'} {len(FAIL)} failed")
sys.exit(1 if FAIL else 0)
