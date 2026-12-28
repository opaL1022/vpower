"""fa3l4_an.py -- verdict of docs/fa3-l4-prereg.md. usage: python3 fa3l4_an.py OUTDIR [smoke]      OUTDIR/rate4/r<rep>_{S,Q,L4}.json, OUTDIR/l4/L4.{bwa,tref}.jsonl, OUTDIR/l4/server.log"""
import collections, glob, json, os, statistics as st, sys
O = sys.argv[1]; SM = len(sys.argv) > 2; A = ["L4"] if SM else ["S", "Q", "L4"]; T, P = 1090.0, 28.2; D, bad = {}, []
def rows(f):
    for l in open(f):
        try: yield json.loads(l)
        except ValueError: pass
W = list(rows(f"{O}/l4/L4.bwa.jsonl")); log = open(f"{O}/l4/server.log", errors="replace").read(); slo = "SLO from" in log
for f in sorted(glob.glob(f"{O}/rate4/r*_*.json")):
    b = json.load(open(f)); r, a = b["name"].split("_"); r = int(r[1:]); w = [x for x in W if b["mono"] <= x["t"] <= b["mono"] + b["secs"]] if a == "L4" else None; b["w"] = w
    why = [n for n, c in (("requests", all(x["ok"] for x in b["results"]) and len(b["results"]) == b["n"]), ("arm", b["pure"]), ("controller", w is None or (slo and sum(x["cont"] for x in w) >= 20))) if not c]
    if why: bad.append((b["name"], why))
    else: D[r, a] = b
R = [r for r in range(8) if all((r, a) in D for a in A)]; print(f"complete reps {R}, invalid blocks {bad}")
if not R: print("INVALID: no complete rep"); sys.exit(1)
att = lambda b, f=1.0: [x["ttft"] <= T * f and x["tpot"] <= P * f for x in sorted(b["results"], key=lambda x: x["i"])]; q = lambda v, p: sorted(v)[min(len(v) - 1, int(p * len(v)))]; H = {}
print("| arm | within targets | x0.8 | x1.25 | only TTFT miss | only TPOT miss | both | TTFT p50 | TTFT p99 | TPOT p50 | TPOT p99 | ITL p99 | mean latency s |\n|--|" + "--:|" * 12)
for a in A:
    x = [y for r in R for y in D[r, a]["results"]]; H[a] = [100 * st.mean(att(D[r, a])) for r in R]; pool = lambda f: 100 * st.mean(v for r in R for v in att(D[r, a], f)); m = collections.Counter((y["ttft"] > T, y["tpot"] > P) for y in x); tt, tp, g = [y["ttft"] for y in x], [y["tpot"] for y in x], [z for y in x for z in y["gaps"]]
    print(f"| {a} | {pool(1):.1f}% | {pool(.8):.1f}% | {pool(1.25):.1f}% | {m[True, False]} | {m[False, True]} | {m[True, True]} | {q(tt, .5):.0f} | {q(tt, .99):.0f} | {q(tp, .5):.2f} | {q(tp, .99):.2f} | {q(g, .99):.2f} | {st.mean(y['ttft'] + 255 * y['tpot'] for y in x) / 1e3:.2f} |")
print("per rep, %:", "; ".join(f"{a} " + " ".join(f"{h:.1f}" for h in H[a]) for a in A))
print("L4 rungs, share of contended windows per rep:")
for r in R:
    c = collections.Counter(x["rung"] for x in D[r, "L4"]["w"] if x["cont"]); n = sum(c.values()); print(f"   r{r} ({n} windows) " + ", ".join(f"{k} {100 * v / n:.0f}%" for k, v in c.most_common(6)))
if SM:
    try: t = list(rows(f"{O}/l4/L4.tref.jsonl")); print("tref log:", len(t), "rows, last:", json.dumps(t[-1])[:700] if t else "")
    except OSError as e: print("no tref log", e)
    sys.exit(0)
if "Q" in A:
    c = [sum(D[r, "Q"]["calls"][k] for r in R) for k in range(4)]; print(f"Q: share of prefill FA3 calls on the yielding build {100 * c[2] / sum(c):.0f}%")
tq = {5: 2.571, 6: 2.447, 7: 2.365}
def cmp(a, b):
    d = [x - y for x, y in zip(H[a], H[b])]; m = st.mean(d); h = tq.get(len(d) - 1, float("nan")) * st.stdev(d) / len(d) ** .5; print(f"{a} - {b}: per rep {[round(x, 1) for x in d]} mean {m:+.1f} points, paired t 95% {m - h:+.1f} .. {m + h:+.1f}, not worse in {sum(x >= 0 for x in d)}/{len(d)}"); return m, sum(x >= 0 for x in d) / len(d)
qs, ql, _ = cmp("Q", "S"), cmp("Q", "L4"), cmp("L4", "S"); valid = len(R) >= 6
v1 = "REPRODUCED" if qs[0] >= 2 and qs[1] >= .75 else "NOT REPRODUCED"
v2 = "n/a (Q closed)" if v1 != "REPRODUCED" else "Q HAS ITS OWN CASE" if ql[0] >= 2 and ql[1] >= .625 else "L4 COVERS IT, Q CLOSED" if ql[0] <= -2 else "TIE, NOT ON ITS OWN"
print(f"VERDICT 1 (Q against S): {v1}\nVERDICT 2 (Q against L4): {v2}" + ("" if valid else "\nINVALID: fewer than 6 complete reps"))
