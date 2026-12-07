"""P2 section 49: BWA-TP2 v1 serving (step 3) validity + report. Gate-4 scorer (mg_gate4.py v3) adapted to one TP2 slot with
three arms on the same GPU pair: mixed (reference), PRIO + NCCL_CGA_CLUSTER_SIZE=1, BWA-TP2 (M2b, pyhook47 own mark).
usage: python3 mg_gate5.py <dir with bw3s{a,c}1_<job>_S> <job>
Validity per workload (a: 8..32 x 1000, c: 2..8 x 600), for PRIO and BWA: mg_gate2.py vs mixed (completion / clean logs / text
identity as in gate 4), mg_snap.py S1 (one agreement per iteration), D probe >= 30 with and without P; for BWA additionally the
section 46 agreement checks (mg_bw2s_score.py logic): identical agreed-rung sequences on both ranks, identical decode-yield counts per
prefill-launch checkpoint, rank 1 without controller, rank 0 with exactly one, 0 HANG / RANK MISMATCH / CROSS / sitecustomize errors.
Report: score_multi v1 / deadline k=3 (SLO = this job's TP2 mixed solo of the workload), E5 / E7, rung-change count of BWA.
"""
import json
import os
import re
import statistics as st
import subprocess
import sys
import collections

B, J = sys.argv[1], sys.argv[2]
HERE = os.path.dirname(os.path.abspath(__file__))
MIX = "mixed4096_p256"
# v2 (section 51): argv[3] = run-dir tag (default bw3s), argv[4] = PD-arm suffix (default _cg1; the fix arms: _pn_dcap_cg1)
TAG = sys.argv[3] if len(sys.argv) > 3 else "bw3s"
SFX = sys.argv[4] if len(sys.argv) > 4 else "_cg1"
PDG = "pdpriogo_p256_v3_kE_kL_kI_kV4096_kO_kX4_kC" + SFX
BWA = "pdpriogo_p256_v3_kE_kL_kI_kV4096_kO_kX4_kC_kdM2b" + SFX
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
    T = os.path.join(B, f"{TAG}{wl}1_{J}_S")
    if not os.path.isdir(T):
        ck(False, f"({wl}) run dir {T} missing"); continue
    nr = "warm=64,solo=64," + ",".join(f"r{r}={n}" for r in rates.split())
    for arm in (PDG, BWA):
        rc, out = run([os.path.join(HERE, "mg_gate2.py"), T, MIX, arm, nr])
        bad = [l for l in out.splitlines() if l.startswith("FAIL")]
        ck(rc == 0, f"({wl}) mg_gate2 mixed vs {arm[-12:]}: {len(bad)} failed {bad[:4]}")
        rc, out = run([os.path.join(HERE, "mg_snap.py"), T, MIX, arm])
        s1 = [l for l in out.splitlines() if " S1 " in l]
        ck(len(s1) == 2 and all(l.startswith("PASS") for l in s1), f"({wl}) S1 one agreement per iteration [{arm[-12:]}]: {s1}")
        for l in out.splitlines():
            if " S2 " in l or "report [" in l:
                print(f"   ({wl}) [{arm[-12:]}] {l.strip()}")
    # section 46 agreement checks on the BWA arm
    f = os.path.join(T, f"{BWA}.server.log")
    t = open(f, errors="replace").read().replace("\r", "\n") if os.path.exists(f) else ""
    rung = {r: re.findall(r"\[vp_tp2 r%s\] bwa rung -> (\d+) at iteration (\d+)" % r, t) for r in "01"}
    y = collections.defaultdict(list)
    for k, v in re.findall(r"\[vp_pdmux\] prefill launches (\d+) boosted \d+ decode yields (\d+)", t):
        y[k].append(v)
    ybad = [k for k, v in y.items() if len(set(v)) > 1 or len(v) != 2]
    ck(bool(rung["0"]) and rung["0"] == rung["1"], f"({wl}) [bwa] agreed rung sequences identical on both ranks ({len(rung['0'])} / {len(rung['1'])} changes)")
    ck(bool(y) and not ybad, f"({wl}) [bwa] decode yields equal per prefill-launch checkpoint ({len(y)} checkpoints, {len(ybad)} bad)")
    ck(t.count("[vp_bwa r1] rank 1: no controller") == 1, f"({wl}) [bwa] rank 1 without controller")
    ck(len(re.findall(r"\[vp_bwa r0\] pacing at layer.*controller", t)) == 1, f"({wl}) [bwa] rank 0 exactly one controller")
    for pat in ("] HANG:", "RANK MISMATCH", "CROSS:", "Error in sitecustomize"):
        ck(pat not in t, f"({wl}) [bwa] no '{pat}'")
    hit = re.findall(r"own mark: all_reduce stop/start hooks hit capture=(\d+) eager=(\d+)", t)
    print(f"   ({wl}) [bwa] rung changes {len(rung['0'])} (first {rung['0'][:6]}); own-mark hook hits {hit[:2]}")
    # E5 / E7 (report) + D probe validity
    for arm in (MIX, PDG, BWA):
        S = [csvrows(os.path.join(T, f"{arm}.r{r}.steps.csv")) for r in "01"]
        pr0 = [float(x["gpu_ms"]) * 1e3 for x in S[0] if x.get("kind") == "probe" and x.get("pf_inflight") == "0"]
        pr1 = [float(x["gpu_ms"]) * 1e3 for x in S[0] if x.get("kind") == "probe" and x.get("pf_inflight") not in (None, "0")]
        d0 = {x["idx"]: float(x["gpu_ms"]) for x in S[0] if x.get("kind") == "dec"}
        rel = [abs(d0[x["idx"]] - float(x["gpu_ms"])) / max(1e-9, (d0[x["idx"]] + float(x["gpu_ms"])) / 2)
               for x in S[1] if x.get("kind") == "dec" and x["idx"] in d0]
        md = lambda v: f"{st.median(v):.1f}" if v else "-"
        e5 = f"{st.median(pr1) - st.median(pr0):+.1f} us" if pr0 and pr1 else "-"
        print(f"   ({wl}) [{arm[-14:]}] E5 D probe p50 no-P {md(pr0)} (n {len(pr0)}) P {md(pr1)} (n {len(pr1)}) incr {e5}; "
              f"E7 |r0-r1| GPU step p50 {st.median(rel) * 100 if rel else float('nan'):.2f}% ({len(rel)} steps)")
        if arm != MIX:
            ck(len(pr0) >= 30 and len(pr1) >= 30, f"({wl}) [{arm[-12:]}] D probe >=30 with and without P ({len(pr0)} / {len(pr1)})")
    ref = os.path.join(T, f"{MIX}.solo.json")
    args = [os.path.join(HERE, "score_multi.py"), ref] + [f"{lb}={os.path.join(T, a)}.r[0-9]*.json" for lb, a in (("mixed", MIX), ("prio_cg1", PDG), ("bwa_tp2", BWA))]
    rc, out = run(args)
    keep = False
    for l in out.splitlines():
        if re.match(r"^#+ ", l) or l.startswith("**"):
            keep = bool(re.search(r"v1|deadline k=3", l))
        if keep:
            print("   " + l)
print(f"\nGATE5 VALIDITY {'PASS' if not FAIL else 'FAIL'} {len(FAIL)} failed")
sys.exit(1 if FAIL else 0)
