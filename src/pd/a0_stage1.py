"""a0_stage1.py -- two-stage grid, stage 1: locate the tight-90% crossing of each arm from the coarse (300-request)
grid (not scored). Thresholds = solo of the mixed4096 arm in the same job. Prints, per arm, the last grid rate with
attainment >= 90% and the first one below, and proposes stage-2 rates (both bracket points + the midpoint).
usage: python3 a0_stage1.py results/a0 <tag>   e.g. a0ia1s"""
import sys, os, glob, json
sys.path.insert(0, os.path.dirname(__file__))
import score as S
root, tag = sys.argv[1:3]
dirs = sorted(glob.glob(os.path.join(root, tag + "_*")))
arms = {}
for d in dirs:
    for f in glob.glob(os.path.join(d, "*.solo.json")):
        arms[os.path.basename(f)[:-len(".solo.json")]] = d
base = next(a for a in arms if a.startswith("mixed"))
solo = S.solo_vals(os.path.join(arms[base], base + ".solo.json"))
for arm, d in sorted(arms.items()):
    pts = sorted((S.point(f, solo) for f in glob.glob(os.path.join(d, arm + ".r*.json"))), key=lambda p: p["rate"])
    att = [(p["rate"], p["att7.5"]) for p in pts]
    lo = max([r for r, a in att if a >= 0.9], default=None)
    hi = min([r for r, a in att if a < 0.9 and (lo is None or r > lo)], default=None)
    prop = sorted(set(x for x in (lo, (lo + hi) / 2 if lo and hi else None, hi) if x))
    print(f"{arm}: " + " ".join(f"{r:g}:{a*100:.0f}%" for r, a in att) + f" | bracket {lo}..{hi} -> stage-2 rates {' '.join(f'{x:g}' for x in prop)}")
