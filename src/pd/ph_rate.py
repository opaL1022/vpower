"""ph_rate.py -- registered phase-rate rule (pd/MULTIGPU_4GPU_COMPARE.md section 3.1): factor x v1 @90% goodput of one arm.
usage: python ph_rate.py <ref solo json> <glob of the arm's rate jsons> [factor=0.7]
Prints the rate (req/s). Exit 2 if the v1 @90% goodput is outside the rate grid ('<x' or '>=x'): the rule is then undefined and
the job must stop (no extrapolation)."""
import os, re, subprocess, sys
ref, g = sys.argv[1], sys.argv[2]
f = float(sys.argv[3]) if len(sys.argv) > 3 else 0.7
out = subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "score_multi.py"), ref, f"thisarm={g}"],
                     capture_output=True, text=True).stdout
keep = False
for l in out.splitlines():
    if l.startswith("#"):
        keep = "v1 tight" in l
    m = re.match(r"\|\s*thisarm\s*\|\s*([^|]+?)\s*\|", l) if keep else None
    if m:
        v = m.group(1)
        if not re.fullmatch(r"[0-9.]+", v):
            print(f"v1@90 goodput {v} is outside the grid", file=sys.stderr); sys.exit(2)
        print(f"{f * float(v):.3f}"); print(f"v1@90 {v} x {f}", file=sys.stderr); sys.exit(0)
print("no v1 row for arm in score_multi output", file=sys.stderr); sys.exit(3)
