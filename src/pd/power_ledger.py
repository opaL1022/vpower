"""power_ledger.py -- decode-only power ledger from jsrv CONCS waves.
usage: python3 power_ledger.py <run dir> [<run dir> ...]
For every "cwin <arm>.c<C> <t0> <t1>" line in the dir's pk_*.out: gpu.csv rows (nvidia-smi, GPU_LMS sampling) inside
[t0 + SKIP, t1 - 1] (SKIP = 3 s, skips the prefill of the wave) -> mean power W, median SM clock, median memory
utilisation %, throttle reasons; from <arm>.c<C>.json: TPOT p50 (ms, = step time at bs ~C), output tok/s;
J/token = mean W / (C / TPOT p50) (decode tokens per second at full batch)."""
import csv, glob, json, os, statistics as st, sys, datetime as dt

SKIP = float(os.environ.get("PL_SKIP", "3"))
print("| arm | C | power W mean | SM MHz p50 | mem util % p50 | reasons | TPOT p50 ms | decode tok/s | J/token |")
print("|--|--:|--:|--:|--:|--|--:|--:|--:|")
for d in sys.argv[1:]:
    g = []
    for r in csv.reader(open(f"{d}/gpu.csv")):
        if not r or r[0].startswith("timestamp"):
            continue
        try:
            t = dt.datetime.strptime(r[0].strip(), "%Y/%m/%d %H:%M:%S.%f").timestamp()
            g.append((t, float(r[1].split()[0]), float(r[2].split()[0]), r[4].strip(), float(r[5].split()[0])))
        except Exception:
            pass
    outs = glob.glob(f"{d}/pk_*.out") + glob.glob(f"{d}/*.out")
    lines = [l for f in outs for l in open(f) if l.strip().startswith("cwin ")]
    seen = set()
    for l in lines:
        _, name, t0, t1 = l.split()
        if name in seen:
            continue
        seen.add(name)
        t0, t1 = float(t0) + SKIP, float(t1) - 1
        w = [x for x in g if t0 <= x[0] <= t1]
        if not w:
            continue
        j = json.load(open(f"{d}/{name}.json"))
        tp = sorted((sum(l_) / len(l_)) * 1e3 for l_ in j["itls"] if l_)
        tpot = tp[len(tp) // 2]
        c = int(name.rsplit(".c", 1)[1])
        pw = st.mean(x[2] for x in w)
        rate = c / (tpot / 1e3)
        print(f"| {name.rsplit('.c',1)[0]} | {c} | {pw:.0f} | {st.median(x[1] for x in w):.0f} | {st.median(x[4] for x in w):.0f} | "
              f"{'/'.join(sorted(set(x[3] for x in w)))} | {tpot:.2f} | {rate:.0f} | {pw / rate:.3f} |")
