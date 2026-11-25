"""score_multi_dirs.py -- run score_multi.py on arms whose rate points are spread over several run directories.
usage: python3 score_multi_dirs.py <ref solo json> <label>=<arm file stem>@<dir>[,<dir>...] [...]
(symlinks every <dir>/<stem>.r*.json of an arm into one temporary directory, then calls score_multi.py)"""
import glob, os, subprocess, sys, tempfile
ref, specs = sys.argv[1], sys.argv[2:]
args = []
for sp in specs:
    lab, rest = sp.split("=", 1)
    stem, dirs = rest.split("@", 1)
    d = tempfile.mkdtemp(prefix="smd_")
    for dd in dirs.split(","):
        for f in glob.glob(f"{dd}/{stem}.r*.json"):
            dst = os.path.join(d, os.path.basename(f))
            if not os.path.exists(dst):
                os.symlink(os.path.abspath(f), dst)
    args.append(f"{lab}={d}/{stem}.r*.json")
here = os.path.dirname(os.path.abspath(__file__))
r = subprocess.run([sys.executable, os.path.join(here, "score_multi.py"), ref] + args, capture_output=True, text=True, env=os.environ)
sys.stdout.write(r.stdout); sys.stderr.write(r.stderr); sys.exit(r.returncode)
