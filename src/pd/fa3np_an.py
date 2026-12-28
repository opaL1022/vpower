"""fa3np_an.py -- verdict of docs/fa3-np-prereg.md from the block files of fa3np_load.py. usage: python3 fa3np_an.py OUTDIR"""
import collections, glob, json, statistics as st, sys
D = collections.defaultdict(dict); OK = True
q = lambda v, p: sorted(v)[min(len(v) - 1, int(p * len(v)))]
for f in sorted(glob.glob(sys.argv[1] + "/r[0-9]*_*.json")):
    b = json.load(open(f)); r = int(b["name"].split("_")[0][1:]); ok = [x for x in b["results"] if x["ok"]]
    if len(ok) != b["n"] or not b["pure"]: print("INVALID block", b["name"], f"ok {len(ok)}/{b['n']} pure {b['pure']}"); OK = False; continue
    g = [y for x in ok for y in x["gaps"]]
    D[r][b["arm"]] = dict(tpot=st.median(x["tpot"] for x in ok), tpot99=q([x["tpot"] for x in ok], .99), itl50=q(g, .5), itl99=q(g, .99), itlmax=max(g), ttft=st.median(x["ttft"] for x in ok), ttft99=q([x["ttft"] for x in ok], .99), secs=b["secs"])
R = [r for r in sorted(D) if len(D[r]) == 4]; A = ["S", "B", "N", "M32"]; K = ["tpot", "tpot99", "itl50", "itl99", "itlmax", "ttft", "ttft99", "secs"]
if not R: print("no complete rep -> INVALID"); sys.exit(1)
print(f"complete reps {R}\n\n| arm | TPOT p50 | TPOT p99 | ITL p50 | ITL p99 | ITL max | TTFT p50 | TTFT p99 | block s |\n|--|" + "--:|" * 8)
for a in A: print(f"| {a} | " + " | ".join(f"{st.median(D[r][a][k] for r in R):.{0 if k.startswith('ttft') else 2}f}" for k in K) + " |")
print("\nchange against S, paired inside a rep: median [min, max] in %\n\n| arm | TPOT p50 | TPOT p99 | ITL p50 | ITL p99 | TTFT p50 | TTFT p99 |\n|--|" + "--:|" * 6); C = {}
for a in A[1:]:
    row = []
    for k in ["tpot", "tpot99", "itl50", "itl99", "ttft", "ttft99"]:
        v = [100 * (D[r][a][k] / D[r]["S"][k] - 1) for r in R]; C[a, k] = v; row.append(f"{st.median(v):+.1f} [{min(v):+.1f}, {max(v):+.1f}]")
    print(f"| {a} | " + " | ".join(row) + " |")
m = lambda a, k: st.median(C[a, k])
valid = OK and len(R) >= 3 and abs(m("B", "tpot")) <= 2 and abs(m("B", "ttft")) <= 5
print(f"\nvalid: {valid} (all blocks complete and pure {OK}, reps {len(R)} >= 3, |B - S| TPOT {m('B', 'tpot'):+.1f}% <= 2, TTFT {m('B', 'ttft'):+.1f}% <= 5)")
def verdict(a):
    t, f = C[a, "tpot"], m(a, "ttft")
    if m(a, "tpot") <= -5 and max(t) < 0: return "WORTH IT" if f <= 5 else "TRADE-OFF"
    return "CLOSED" if m(a, "tpot") > -2 else "RECORD ONLY"
for a in ("N", "M32"): print(f"VERDICT {a}: {verdict(a) if valid else 'INVALID (' + verdict(a) + ')'}  TPOT p50 {m(a, 'tpot'):+.1f}%, TTFT p50 {m(a, 'ttft'):+.1f}%")
