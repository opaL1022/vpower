"""ladder_check.py -- per-job check of the ladder campaign (pd/LADDER_PREREG.md sections 4-5), after the job's files are pulled.
usage: python ladder_check.py <pack file> <local job dir with g0..g7/> <wl a|b|c|d>
Maps GPU i -> ladder label from the pack line (arm string + hook), runs ladder_score.py (pinned ref, report rate), prints the anchor
verdicts and the L3 chunk-decision count during the scored rate points ((a)(b)(c): must be 0)."""
import csv, glob, os, re, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
pack, jd, wl = sys.argv[1], sys.argv[2], sys.argv[3]
REF = {"a": "972794_g0_mixed_a", "b": "974967_g0_mixed_b", "c": "972794_g4_mixed_c", "d": "974967_g4_mixed_d"}[wl]
RR = {"a": "11", "b": "16", "c": "3", "d": "5"}[wl]
PD = "pdpriogo_p256_v3_kE"
LAB = {("mixed4096_p256_v3", "pyhook41"): "B0", ("mixed4096_p256_v3_kQ3", "pyhook41"): "B0+S",
       ("pdpriogoe_p256_v3_kL_kI_kC", "pyhook41"): "L1", (f"{PD}_kL_kI_kC", "pyhook41"): "L2",
       (f"{PD}_kL_kI_kV4096_kO_kX4_kC", "pyhook41"): "L3", (f"{PD}_kQ3_kL_kI_kV4096_kO_kX4_kC", "pyhook41"): "L3+S",
       (f"{PD}_kL_kI_kV4096_kO_kX4_kC_kcM2b", "pyhook45"): "L4", (f"{PD}_kQ3_kL_kI_kV4096_kO_kX4_kC_kcM2b", "pyhook55"): "L4+S",
       ("mixed2048_p256_v3", "pyhook41"): "M2048", ("mixed1024_p256_v3", "pyhook41"): "M1024", ("muxwise_p256_v3", "pyhook41"): "MUX",
       ("npdmps50_p256_v3", "pyhook41"): "SEMI", ("pdspread40_p256_v3", "pyhook41"): "GC40",
       (f"{PD}_kL_kI_kV4096_kX4_kC", "pyhook41"): "L3c"}
WLC = {"a": "a", "b": "b", "c": "c", "d": "m"}[wl]
arms = []
for i, l in enumerate(open(pack)):
    if f'WLS="{WLC}"' not in l:
        continue
    a = re.search(r'ARMS="([^"]+)"', l).group(1); h = re.search(r"HOOK=(\w+)", l).group(1)
    arms.append((LAB.get((a, h), a), f"{jd}/g{i}/{a}", i))
args = [f"{lab}={p}" for lab, p, _ in arms if glob.glob(p + ".r*.json")]
missing = [f"{lab}(g{i})" for lab, p, i in arms if not glob.glob(p + ".r*.json")]
r = subprocess.run([sys.executable, os.path.join(HERE, "ladder_score.py"), wl, os.path.join(HERE, "../../results/lad/ref", REF + ".solo.json"), RR] + args,
                   capture_output=True, text=True)
print(r.stdout); print(f"ladder_score rc={r.returncode}" + (f"; MISSING arms: {missing}" if missing else ""))
v1 = {}
for line in r.stdout.splitlines():
    m = re.match(r"\| (\S+) \| ([<>=]*[0-9.]+)", line)
    if m and m.group(1) not in v1:
        v1[m.group(1)] = m.group(2)
BOUNDS = {"a": {"B0": (15.2, 16.0), "L3": (12.5, 13.4), "L4": (15.0, 15.8)}, "c": {"L3": (3.30, 3.70)}}.get(wl, {})
for lab, (lo, hi) in BOUNDS.items():
    x = v1.get(lab)
    try:
        ok = lo <= float(x.lstrip("<>=")) <= hi and not x.startswith(("<", ">"))
    except Exception:
        ok = False
    print(f"ANCHOR {lab} ({wl}) v1@90 = {x}: {'PASS' if ok else 'OUT OF BOUNDS -> STOP'} [{lo}, {hi}]")
for lab, p, i in arms:   # L3 chunk decisions during the scored benches: rows with a real batch (> 64 tokens)
    if lab == "L3":
        f = p + ".adapt.csv"
        if os.path.exists(f):
            rows = list(csv.DictReader(open(f)))
            ch = [x for x in rows if x["decision"] == "chunk" and int(float(x.get("batch_tokens") or 0)) > 64]
            print(f"L3 chunk decisions (batch > 64 tok): {len(ch)} of {len(rows)}" + ("" if wl == "d" else ("  OK (L2==L3)" if not ch else "  NONZERO -> report")))
        else:
            print("L3 adapt.csv missing")
