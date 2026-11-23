"""score.py -- SCOREBOARD v1 scoring for SGLang bench_serving --output-details JSON (extends src/rescore_s12.py).

Layout: <dir>/<arm>.solo.json (concurrency 1) and <dir>/<arm>.r<rate>.json (Poisson at <rate> req/s).
Usage: python3 score.py --solo <dir>:<arm> <dir>:<arm>[:label] ...   (all arms scored with the same solo thresholds)

Per request i (first/last 10% of requests dropped; bench_serving lists requests in arrival order):
  TTFT_i = ttfts[i];  TPOT_i = (last token - first token)/(out-1) = mean(itls[i])
  attained(k) <=> TTFT_i <= k*TTFT_solo  and  TPOT_i <= k*TPOT_solo,   k = 7.5 (tight), 10 (loose)
TTFT_solo / TPOT_solo = medians over the solo run (fixed input length, so no interpolation over L_in is needed).
goodput(p) = largest rate with attainment >= p (p = 90%, 99%), linear interpolation between the last grid point that
  meets p and the next one that does not. Reported as '>=R' if every grid point meets p, '<R' if none does.
good output tok/s = output tok/s x attained fraction at each grid point, interpolated at the goodput rate.
Secondary (Sarathi): P99 over all inter-token gaps (kept requests) <= m*T_iter, m = 5 / 25, with T_iter = median solo
  ITL; plus median queueing delay < 2 s, approximated as median(TTFT_i - TTFT_solo) (bench_serving has no per-request
  queue timestamps). capacity = largest rate meeting both, interpolated the same way.
"""
import json, os, sys, argparse, re, statistics


def load(path):
    d = json.load(open(path))
    tt, itl, ol = d["ttfts"], d["itls"], d["output_lens"]
    n = len(tt); lo, hi = int(n * .1), int(n * .9)
    keep = [i for i in range(lo, hi) if itl[i] and (not d.get("errors") or not d["errors"][i])]
    return d, keep


def q(v, p):
    v = sorted(v); return v[min(len(v) - 1, int(len(v) * p))] if v else float("nan")


def solo_vals(path):
    d = json.load(open(path))
    tt = [t for t in d["ttfts"] if t]
    tp = [sum(x) / len(x) for x in d["itls"] if x]
    gaps = [g for x in d["itls"] for g in x]
    return dict(ttft=statistics.median(tt), tpot=statistics.median(tp), titer=statistics.median(gaps), n=len(tt))


def point(path, solo):
    d, keep = load(path)
    tt, itl = d["ttfts"], d["itls"]
    tpot = {i: sum(itl[i]) / len(itl[i]) for i in keep}
    res = dict(rate=d["request_rate"], n=len(d["ttfts"]), kept=len(keep), tok_s=d["output_throughput"],
               req_s=d["request_throughput"])
    for k in (7.5, 10):
        att = sum(1 for i in keep if tt[i] <= k * solo["ttft"] and tpot[i] <= k * solo["tpot"])
        res[f"att{k}"] = att / len(keep) if keep else 0.0
    gaps = [g for i in keep for g in itl[i]]
    res["tbt_p99"] = q(gaps, .99)
    res["queue_med"] = statistics.median([tt[i] - solo["ttft"] for i in keep]) if keep else float("nan")
    ttk = [tt[i] for i in keep]; tpk = list(tpot.values())
    res.update(ttft_p50=q(ttk, .5), ttft_p90=q(ttk, .9), ttft_p99=q(ttk, .99), tpot_p50=q(tpk, .5), tpot_p99=q(tpk, .99),
               itl_p50=q(gaps, .5))
    return res


def cross(pts, ok, val=None):
    """largest rate meeting ok(); linear interpolation of the metric val() between bracketing points."""
    pts = sorted(pts, key=lambda p: p["rate"])
    if not pts:
        return "n/a", None
    if not ok(pts[0]):
        return f"<{pts[0]['rate']:g}", None
    for a, b in zip(pts, pts[1:]):
        if ok(a) and not ok(b):
            if val is None:
                return f"{a['rate']:g}", a
            va, vb, th = val(a), val(b), val.th
            r = a["rate"] + (b["rate"] - a["rate"]) * (va - th) / (va - vb) if va != vb else a["rate"]
            return f"{r:.2f}", (a, b, r)
    return f">={pts[-1]['rate']:g}", pts[-1]


class V:
    def __init__(self, f, th, sign=1):
        self.f, self.th, self.sign = f, th, sign

    def __call__(self, p):
        return self.f(p)


def score_arm(d, arm, solo):
    files = [f for f in os.listdir(d) if re.match(re.escape(arm) + r"\.r[\d.]+\.json$", f)]
    pts = [point(os.path.join(d, f), solo) for f in files]
    pts.sort(key=lambda p: p["rate"])
    out = dict(arm=arm, pts=pts)
    for k in (7.5, 10):
        for p in (0.90, 0.99):
            v = V(lambda x, k=k: x[f"att{k}"], p)
            g, br = cross(pts, lambda x, k=k, p=p: x[f"att{k}"] >= p, v)
            out[f"gp{k}_{int(p*100)}"] = g
            gtok = None
            if isinstance(br, tuple):
                a, b, r = br
                ga, gb = a["tok_s"] * a[f"att{k}"], b["tok_s"] * b[f"att{k}"]
                gtok = ga + (gb - ga) * (r - a["rate"]) / (b["rate"] - a["rate"])
            elif isinstance(br, dict):
                gtok = br["tok_s"] * br[f"att{k}"]
            out[f"gtok{k}_{int(p*100)}"] = gtok
    for m in (5, 25):
        ok = lambda x, m=m: x["tbt_p99"] <= m * solo["titer"] and x["queue_med"] < 2.0
        v = V(lambda x, m=m: x["tbt_p99"] / (m * solo["titer"]), 1.0)
        g, _ = cross(pts, ok)
        out[f"cap{m}"] = g
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--solo", required=True, help="dir:arm whose <arm>.solo.json defines the thresholds")
    ap.add_argument("arms", nargs="+")
    ap.add_argument("--per-point", action="store_true")
    a = ap.parse_args()
    sd, sa = a.solo.split(":")[:2]
    solo = solo_vals(os.path.join(sd, sa + ".solo.json"))
    print(f"solo from {sa}: TTFT {solo['ttft']*1e3:.1f} ms, TPOT {solo['tpot']*1e3:.2f} ms, T_iter {solo['titer']*1e3:.2f} ms (n={solo['n']})")
    print(f"thresholds: tight TTFT<={7.5*solo['ttft']*1e3:.0f} ms & TPOT<={7.5*solo['tpot']*1e3:.1f} ms; loose {10*solo['ttft']*1e3:.0f} / {10*solo['tpot']*1e3:.1f} ms; "
          f"TBT p99 <= {5*solo['titer']*1e3:.1f} / {25*solo['titer']*1e3:.1f} ms\n")
    print("| arm | goodput tight 90% (req/s) | loose 90% | tight 99% | loose 99% | good tok/s tight 90% | loose 90% | cap m=5 | cap m=25 |")
    print("|--|--:|--:|--:|--:|--:|--:|--:|--:|")
    res = []
    for spec in a.arms:
        parts = spec.split(":"); d, arm = parts[0], parts[1]; lab = parts[2] if len(parts) > 2 else arm
        r = score_arm(d, arm, solo); r["label"] = lab; res.append(r)
        f = lambda x: f"{x:.0f}" if x is not None else "—"
        print(f"| {lab} | {r['gp7.5_90']} | {r['gp10_90']} | {r['gp7.5_99']} | {r['gp10_99']} | {f(r['gtok7.5_90'])} | {f(r['gtok10_90'])} | {r['cap5']} | {r['cap25']} |")
    if a.per_point:
        for r in res:
            print(f"\n#### {r['label']}")
            print("| rate | n kept | req/s | out tok/s | att tight | att loose | TTFT p50/p90/p99 ms | TPOT p50/p99 ms | TBT p99 ms | queue med s |")
            print("|--:|--:|--:|--:|--:|--:|--|--|--:|--:|")
            for p in r["pts"]:
                print(f"| {p['rate']:g} | {p['kept']} | {p['req_s']:.2f} | {p['tok_s']:.0f} | {p['att7.5']*100:.1f}% | {p['att10']*100:.1f}% | "
                      f"{p['ttft_p50']*1e3:.0f}/{p['ttft_p90']*1e3:.0f}/{p['ttft_p99']*1e3:.0f} | {p['tpot_p50']*1e3:.1f}/{p['tpot_p99']*1e3:.1f} | "
                      f"{p['tbt_p99']*1e3:.1f} | {p['queue_med']:.2f} |")


if __name__ == "__main__":
    main()
