"""ladder_score.py -- scoring of one ladder job (pd/LADDER_PREREG.md section 4), from the bench_serving --output-details JSONs.
usage: python ladder_score.py <wl a|b|c|d> <pinned ref solo json> <report rate> <label>=<path prefix up to the arm name> [...]
  e.g. B0=results/lad/a1_997000/g0/mixed4096_p256_v3
Prints, per arm (all from the same raw files):
  1. score_multi.py (TBT=step) v1 tight, deadline k=3 and joint goodput @90 / @99, and the Sarathi m=5 largest passing rate
     (p90 / p99 TBT <= 5*T_iter, queueing median < 2 s; REPORT section 0 uses the p99 version), with the pinned ref, and again with the same-job B0
     solo as ref (bracketed) when a label B0 is given;
  2. at the report rate: TTFT P50 / P99, TBT (step deliveries, all tokens pooled) P50 / P99, output and total tok/s, accept length;
     saturation = max output tok/s over the grid;
  3. trace identity: per rate point sha256(rate, num_prompts, input_lens, output_lens) must be identical across arms.
Exit code 2 if any identity hash differs or a rate point is missing in some arm."""
import glob, hashlib, json, os, re, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
wl, ref, rr = sys.argv[1], sys.argv[2], float(sys.argv[3])
arms = [a.split("=", 1) for a in sys.argv[4:]]


def pct(v, q):
    v = sorted(v); return v[min(len(v) - 1, int(q * len(v)))] if v else float("nan")


def deliveries(l):   # same merge as score_multi.py TBT=step
    out = []
    for g in l:
        if out and g == out[-1][1]:
            out[-1] = (out[-1][0] + g, g)
        else:
            out.append((g, g))
    return [a for a, _ in out]


def rates(prefix):
    d = {}
    for f in glob.glob(prefix + ".r*.json"):
        m = re.search(r"\.r([0-9.]+)\.json$", f)
        if m:
            d[float(m.group(1))] = f
    return d


FAMS = ("v1 tight", "deadline k=3", "joint", "sarathi m=5")   # sarathi m=5: columns are the p90 / p99-TBT versions (REPORT section 0)


def score(refj):
    env = dict(os.environ, TBT="step", SARATHI_MS="5")
    cmd = [sys.executable, os.path.join(HERE, "score_multi.py"), refj] + [f"{l}={p}.r*.json" for l, p in arms]
    out = subprocess.run(cmd, env=env, capture_output=True, text=True).stdout
    res = {}; fam = None
    for line in out.splitlines():
        if line.startswith("#### "):
            fam = line[5:].strip().split(" (")[0]
        elif fam in FAMS and line.startswith("| ") and not line.startswith("| arm"):
            c = [x.strip() for x in line.strip("|").split("|")]
            res[(fam, c[0])] = (c[1], c[2])
    return res, out.splitlines()[:3]


pin, hdr = score(ref)
same = {}
b0 = dict(arms).get("B0")
if b0 and os.path.exists(b0 + ".solo.json"):
    same, _ = score(b0 + ".solo.json")
print(f"## ladder score: workload ({wl}), ref pinned = {os.path.basename(ref)}; brackets = same-job B0 solo as ref")
print("\n".join("  " + h for h in hdr))
print("\n| arm | v1 @90 | v1 @99 | deadline k=3 @90 | deadline k=3 @99 | joint @90 | joint @99 | Sarathi p90 TBT<=5Ti | Sarathi p99 TBT<=5Ti |\n"
      "|--|--:|--:|--:|--:|--:|--:|--:|--:|")
for lab, _ in arms:
    c = []
    for fam in FAMS:
        p = pin.get((fam, lab), ("?", "?")); s = same.get((fam, lab), ("", ""))
        c += [f"{p[i]}" + (f" ({s[i]})" if s[i] else "") for i in (0, 1)]
    print(f"| {lab} | " + " | ".join(c) + " |")
print(f"\n### at the report rate r{rr:g} (TBT = step deliveries) and saturation\n"
      "| arm | TTFT P50 | TTFT P99 | TBT P50 | TBT P99 | out tok/s | total tok/s | accept len | sat. out tok/s (rate) |\n"
      "|--|--:|--:|--:|--:|--:|--:|--:|--:|")
H = {}; bad = 0
for lab, p in arms:
    R = rates(p)
    for r, f in R.items():
        j = json.load(open(f))
        H.setdefault(r, {})[lab] = hashlib.sha256(json.dumps([r, len(j["input_lens"]), j["input_lens"], j["output_lens"]]).encode()).hexdigest()[:16]
    sat = max(((json.load(open(f))["output_throughput"], r) for r, f in R.items()), default=(float("nan"), 0))
    if rr not in R:
        print(f"| {lab} | missing r{rr:g} |"); bad = 1; continue
    j = json.load(open(R[rr]))
    tt = [t * 1e3 for t in j["ttfts"] if t]
    tb = [g for l in j["itls"] if l for g in deliveries([x * 1e3 for x in l])]
    al = j.get("accept_length")
    print(f"| {lab} | {pct(tt, .5):.0f} | {pct(tt, .99):.0f} | {pct(tb, .5):.1f} | {pct(tb, .99):.1f} | {j['output_throughput']:.0f} | "
          f"{j['total_throughput']:.0f} | {al:.2f} | {sat[0]:.0f} (r{sat[1]:g}) |" if al else
          f"| {lab} | {pct(tt, .5):.0f} | {pct(tt, .99):.0f} | {pct(tb, .5):.1f} | {pct(tb, .99):.1f} | {j['output_throughput']:.0f} | "
          f"{j['total_throughput']:.0f} | — | {sat[0]:.0f} (r{sat[1]:g}) |")
print("\n### trace identity (sha256 of rate, n, input_lens, output_lens; first 16 hex)")
for r in sorted(H):
    hs = set(H[r].values()); ok = len(hs) == 1 and len(H[r]) == len(arms)
    bad |= not ok
    print(f"  r{r:g}: {'OK ' + next(iter(hs)) if ok else 'MISMATCH ' + json.dumps(H[r])}")
sys.exit(2 if bad else 0)
