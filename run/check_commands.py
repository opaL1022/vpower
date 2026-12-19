"""Offline check (no GPU): the environment and flags that run/serve.sh produces must equal the ones recorded in the logs of the
2026-12-09 ladder jobs. Paths are compared by file name; port, log/output paths and cache directories are ignored.
usage: python3 run/check_commands.py"""
import glob, os, re, shlex, subprocess, sys
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PD = "pdpriogo_p256_v3_kE"; POL = "_kL_kI_kV4096_kO_kX4_kC"
ARMS = {"B0": ("mixed4096_p256_v3", "pyhook41"), "B0S": ("mixed4096_p256_v3_kQ3", "pyhook41"),
        "L1": ("pdpriogoe_p256_v3_kL_kI_kC", "pyhook41"), "L2": (PD + "_kL_kI_kC", "pyhook41"), "L3": (PD + POL, "pyhook41"),
        "L3S": (PD + "_kQ3" + POL, "pyhook41"), "L4": (PD + POL + "_kcM2b", "pyhook45"), "L4S": (PD + "_kQ3" + POL + "_kcM2b", "pyhook55")}
WL = {"a": "a", "b": "b", "c": "c", "m": "d"}
SKIP = {"X", "VP_PD_ADAPT_LOG", "VP_PDMUX_LOG", "VP_BWA_LOG", "VP_BWA_STEPLOG", "VP_BWA_TREF_LOG", "VP_BWA_SLO_FILE", "VP_BWA_CTRL_DIR",
        "TRITON_CACHE_DIR", "DG_JIT_CACHE_DIR"}
PACK = {"VP_DG_SMS_TABLE": "VP_DG_SMS_TABLE", "VP_PD_ADAPT_T": "VP_PD_ADAPT_T", "MOECFG": "SGLANG_MOE_CONFIG_DIR"}  # exported by the pack line


def norm(env, args):
    e = {k: os.path.basename(v) if "/" in v else v for k, v in env.items() if k not in SKIP}
    a, key = {}, None
    for t in args:
        if t.startswith("--"):
            key = t; a[key] = []
        else:
            a[key].append(os.path.basename(t) if "/" in t else t)
    a.pop("--port", None); a.pop("--model-path", None); a.pop("--speculative-draft-model-path", None)
    return e, a


recorded = {}
for f in glob.glob(os.path.join(REPO, "results/lad/*/pk_g*.out")):
    txt = open(f, errors="ignore").read()
    for m in re.finditer(r"^== node .* wl=(\w+) .*?^   env: (.*?)  args: (.*?)  \(taskset", txt, re.M | re.S):
        if "VP_BWA_FIXED" in m[2]:
            continue
        env = dict(t.split("=", 1) for t in m[2].split())
        arm = re.sub(r"\.adapt\.csv$", "", os.path.basename(env["VP_PD_ADAPT_LOG"]))
        recorded.setdefault((arm, env["PYTHONPATH"].rsplit("/", 1)[1], WL.get(m[1], m[1])), []).append((f, env, m[3].split()))
pack = open(os.path.join(REPO, "results/a0q/packfiles/ladder/pack_lad_a1.lst")).readline().split("|")[1]
pack = dict(t.split("=", 1) for t in shlex.split(pack) if "=" in t)
bad = n = 0
for arm, (name, hook) in ARMS.items():
    for wl in "abcd":
        rec = recorded.get((name, hook, wl), [])
        if not rec:
            print(f"--   {arm:4s} ({wl}) no recorded run"); continue
        r = subprocess.run(["bash", os.path.join(REPO, "run/serve.sh"), arm, wl, "--print"], capture_output=True, text=True)
        t = shlex.split(r.stdout); i = t.index("-m")
        got = norm(dict(x.split("=", 1) for x in t[1:i - 1]), t[i + 2:])
        for f, env, args in rec:
            env = dict(env, **{v: pack[k] for k, v in PACK.items()})
            want = norm(env, args); n += 1
            d = [(k, w.get(k), g.get(k)) for w, g in zip(want, got) for k in sorted(set(w) | set(g)) if w.get(k) != g.get(k)]
            print(("OK  " if not d else "DIFF"), f"{arm:4s} ({wl})", os.path.relpath(f, REPO), *(f"\n     {k}: recorded {a} / now {b}" for k, a, b in d))
            bad += bool(d)
print(f"{n} recorded commands compared, {bad} differ"); sys.exit(1 if bad or not n else 0)
