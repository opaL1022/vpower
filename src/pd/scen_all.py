"""scen_all.py -- rescore every scenario in scen_defs.SCEN in both TBT modes.
writes results/a0/scen_<key>.md (TBT=step, primary) and scen_<key>.token.md (bench_serving per-token split).
usage: python3 scen_all.py [key ...]"""
import os, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scen_defs import SCEN
A = "/home/<user>/Documents/vpower/results/a0/"
here = os.path.dirname(os.path.abspath(__file__))
for key in (sys.argv[1:] or SCEN):
    sc = SCEN[key]
    args = [f"{lab}={stem}@" + ",".join(A + d for d in dirs) for lab, (stem, dirs, _) in sc["arms"].items()]
    ref = A + sc["ref"] + "/" + sc.get("ref_stem", "mixed4096_p256_v3") + ".solo.json"
    for mode, suf in (("step", ""), ("token", ".token")):
        env = dict(os.environ, TBT=mode, ATT="1")
        out = subprocess.run([sys.executable, os.path.join(here, "score_multi_dirs.py"), ref] + args, env=env, capture_output=True, text=True)
        open(f"{A}scen_{key}{suf}.md", "w").write(out.stdout)
        if out.returncode or not out.stdout.strip(): print(key, mode, "FAILED", out.stderr[-500:])
    print("done", key)
