"""pareto.py -- TTFT vs P99 TBT Pareto fronts at one rate, colocate side vs PD side.
usage: python3 pareto.py <out prefix> <rate> <mixed4096 solo json> <side>:<label>=<dir>/<arm> [...]
side = C (colocate) or P (PD). Per config: TTFT p50 / p90, P99 TBT (all inter-token gaps), TPOT p50, and the
SCOREBOARD tight attainment at that rate (TTFT <= 7.5 x TTFT_solo and TPOT <= 7.5 x TPOT_solo, solo = the given
mixed4096 solo json of the same node). The Pareto front of each side (lower TTFT p50 and lower P99 TBT) is marked.
Writes <out prefix>.png and prints a markdown table."""
import json, sys

def pct(v, q):
    v = sorted(v); return v[min(len(v) - 1, int(q * len(v)))] if v else float("nan")

out, rate, solo_f, specs = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
s = json.load(open(solo_f))
ts = pct([x for x in s["ttfts"] if x], .5) * 1e3
tp = pct([sum(l) / len(l) for l in s["itls"] if l], .5) * 1e3
TT, TP = 7.5 * ts, 7.5 * tp
rows = []
for sp in specs:
    side, rest = sp.split(":", 1); lab, path = rest.split("=", 1)
    j = json.load(open(f"{path}.r{rate}.json"))
    tt = [x * 1e3 for x in j["ttfts"] if x]
    tpo = [sum(l) / len(l) * 1e3 for l in j["itls"] if l]
    it = [x * 1e3 for l in j["itls"] for x in l]
    ok = sum(1 for t, l in zip(j["ttfts"], j["itls"]) if l and t * 1e3 <= TT and sum(l) / len(l) * 1e3 <= TP)
    n = sum(1 for l in j["itls"] if l)
    rows.append(dict(side=side, lab=lab, p50=pct(tt, .5), p90=pct(tt, .9), tbt=pct(it, .99), tpot=pct(tpo, .5), att=ok / n))

def front(side):
    pts = [r for r in rows if r["side"] == side]
    return [r for r in pts if not any(o is not r and o["p50"] <= r["p50"] and o["tbt"] <= r["tbt"] and (o["p50"] < r["p50"] or o["tbt"] < r["tbt"]) for o in pts)]
F = {id(r) for sd in ("C", "P") for r in front(sd)}
print(f"thresholds (7.5 x mixed4096 solo): TTFT <= {TT:.0f} ms, TPOT <= {TP:.1f} ms; rate {rate} req/s")
print("| side | config | TTFT p50 | TTFT p90 | P99 TBT | TPOT p50 | tight attainment | on own front |")
print("|--|--|--:|--:|--:|--:|--:|--|")
for r in rows:
    print(f"| {'colocate' if r['side'] == 'C' else 'PD'} | {r['lab']} | {r['p50']:.0f} | {r['p90']:.0f} | {r['tbt']:.1f} | {r['tpot']:.1f} | {r['att']:.1%} | {'yes' if id(r) in F else ''} |")
try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
except ImportError:
    sys.exit(0)
fig, ax = plt.subplots(figsize=(7.5, 5))
for side, c, nm in (("C", "C0", "colocate"), ("P", "C3", "PD (pd_prio_go)")):
    pts = [r for r in rows if r["side"] == side]
    ax.scatter([r["tbt"] for r in pts], [r["p50"] for r in pts], color=c, label=f"{nm}: TTFT p50")
    ax.scatter([r["tbt"] for r in pts], [r["p90"] for r in pts], facecolors="none", edgecolors=c, label=f"{nm}: TTFT p90")
    for r in pts:
        ax.annotate(r["lab"], (r["tbt"], r["p50"]), fontsize=7, xytext=(3, 3), textcoords="offset points")
    fr = sorted(front(side), key=lambda r: r["tbt"])
    ax.plot([r["tbt"] for r in fr], [r["p50"] for r in fr], "-", color=c, alpha=.6)
ax.set_xlabel("P99 TBT (ms)"); ax.set_ylabel("TTFT (ms)"); ax.set_yscale("log"); ax.grid(alpha=.3); ax.legend(fontsize=7)
ax.set_title(f"TTFT vs P99 TBT at {rate} req/s (lines = each side's Pareto front on TTFT p50)")
fig.tight_layout(); fig.savefig(out + ".png", dpi=130); print(f"(figure: {out}.png)")
