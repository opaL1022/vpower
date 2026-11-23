#!/usr/bin/env python3
"""pdscore.py -- scoring per SCOREBOARD.md v1 (frozen 2026-11-23; sha256 in SCOREBOARD.sha256), from raw pdbench JSONL.

usage: pdscore.py --solo SOLO.jsonl [SOLO2 ...] --runs RUN.jsonl [RUN2 ...] [--trim 0.1] [--json out.json]
  SOLO files: concurrency-1 runs (closed loop, conc 1) under the best-baseline config, possibly several input lengths.
  RUN files : open-loop Poisson runs of ONE arm (same model/workload/config) at several rates; the repetition is
              taken from the header's --tag (e.g. rep1/rep2), the rate from --rate.

Definitions (SCOREBOARD.md v1):
  TTFT  = first streamed token - arrival (scheduled Poisson arrival time).
  TPOT  = (last token - first token) / (tokens_predicted - 1)   [tokens_predicted from the server's final message].
  TTFT_solo(L), TPOT_solo(L): medians of the solo runs per input length, linearly interpolated in L (clamped).
  attained(k) <=> TTFT <= k*TTFT_solo(L_in) and TPOT <= k*TPOT_solo(L_in)   (k = 7.5, 10); errors = not attained.
  goodput_q(k) = largest rate with attainment >= q (q = 0.90, 0.99): scan rates upward, last passing rate r_i, linear
              interpolation of attainment between r_i and the next (failing) rate r_{i+1}.  '>=' = never failed.
  good tok/s = output tokens of attained requests / window span.
  TBT   = gaps between consecutive streamed chunks, all requests pooled (a chunk carrying >1 token -- llama-server
          holds tokens with incomplete UTF-8 -- counts as one gap; held fraction is reported).
  T_iter = median TBT of the solo run(s) whose input length is closest to the workload's median input length.
  capacity(m) = largest rate with P99 TBT <= m*T_iter (m = 5, 25) AND median queueing delay < 2 s, interpolated the
              same way on each condition's margin; queueing = first token - arrival - server prompt_ms.
  Window: requests sorted by arrival; the first and last 10% (--trim) are dropped.
"""
import argparse, json, math, sys
from collections import defaultdict

ap = argparse.ArgumentParser()
ap.add_argument("--solo", nargs="+", required=True)
ap.add_argument("--runs", nargs="+", required=True)
ap.add_argument("--trim", type=float, default=0.10)
ap.add_argument("--json", default="")
ap.add_argument("--quiet", action="store_true")
a = ap.parse_args()


def pct(v, p):
    if not v:
        return float("nan")
    v = sorted(v); k = (len(v) - 1) * p; f = int(k); c = min(f + 1, len(v) - 1)
    return v[f] + (v[c] - v[f]) * (k - f)


def load(fn):
    hdr, recs = None, []
    for l in open(fn):
        d = json.loads(l)
        if d.get("header"):
            hdr = d
        elif "i" in d:
            recs.append(d)
    return hdr, recs


def ok(r):
    return (not r["err"]) and r["chunks"] and r["final"] and r["final"].get("tokens_predicted")


def ttft(r):
    return r["chunks"][0][0] - r["arrival"]


def tpot(r):
    n = r["final"]["tokens_predicted"]
    return (r["chunks"][-1][0] - r["chunks"][0][0]) / (n - 1) if n > 1 else None


def gaps(r):
    ts = [c[0] for c in r["chunks"]]
    return [b - x for x, b in zip(ts, ts[1:])]


# ---- solo thresholds
by_L = defaultdict(lambda: {"ttft": [], "tpot": [], "gap": []})
for fn in a.solo:
    _, recs = load(fn)
    for r in recs:
        if not ok(r):
            continue
        d = by_L[r["L_in"]]
        d["ttft"].append(r["chunks"][0][0] - r["send"])  # closed loop: arrival == send
        t = tpot(r)
        if t is not None:
            d["tpot"].append(t)
        d["gap"] += gaps(r)
Ls = sorted(by_L)
solo_tab = {L: (pct(by_L[L]["ttft"], .5), pct(by_L[L]["tpot"], .5), pct(by_L[L]["gap"], .5)) for L in Ls}


def interp(L, idx):
    pts = [(x, solo_tab[x][idx]) for x in Ls if not math.isnan(solo_tab[x][idx])]
    if not pts:
        return float("nan")
    if L <= pts[0][0]:
        return pts[0][1]
    if L >= pts[-1][0]:
        return pts[-1][1]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x0 <= L <= x1:
            return y0 + (y1 - y0) * (L - x0) / (x1 - x0)


# ---- runs
runs = []
for fn in a.runs:
    hdr, recs = load(fn)
    if hdr is None or not recs:  # placeholder / skipped arm
        print(f"skip {fn} (no header or no records)", file=sys.stderr)
        continue
    recs.sort(key=lambda r: r["arrival"])
    n = len(recs); k = int(n * a.trim)
    win = recs[k:n - k]
    good = [r for r in win if ok(r)]
    medL = pct([r["L_in"] for r in win], .5)
    Lt = min(Ls, key=lambda x: abs(x - medL))
    T_iter = solo_tab[Lt][2]
    span = max(r["done"] for r in win) - min(r["arrival"] for r in win)
    res = {"file": fn.split("/")[-1], "rate": hdr["args"]["rate"], "tag": hdr["args"].get("tag", ""), "n_win": len(win),
           "n_err": len(win) - len(good), "T_iter_ms": T_iter * 1e3}
    for kk in (7.5, 10):
        att = [r for r in good if ttft(r) <= kk * interp(r["L_in"], 0) and
               (tpot(r) is None or tpot(r) <= kk * interp(r["L_in"], 1))]
        res[f"attain_k{kk}"] = len(att) / len(win)
        res[f"good_tok_s_k{kk}"] = sum(r["final"]["tokens_predicted"] for r in att) / span
    allg = [g for r in good for g in gaps(r)]
    q = [r["chunks"][0][0] - r["arrival"] - r["final"]["timings"]["prompt_ms"] / 1e3 for r in good if r["final"].get("timings")]
    ntok = sum(r["final"]["tokens_predicted"] for r in good)
    held = ntok - sum(c[1] for r in good for c in r["chunks"])
    tt = [ttft(r) for r in good]; tp = [t for t in (tpot(r) for r in good) if t is not None]
    # integrity counts (must all be 0): errors, mid-stream zero chunks, prompt-cache hits, short outputs
    res["n_zero_chunk_reqs"] = sum(1 for r in win if r.get("n_zero_chunks"))
    res["n_cache_hit"] = sum(1 for r in good if (r["final"].get("timings") or {}).get("cache_n", 0) > 0)
    res["n_short"] = sum(1 for r in good if r["final"]["tokens_predicted"] != r["L_out_req"])
    res.update({"tok_s": ntok / span, "p99_tbt_ms": pct(allg, .99) * 1e3, "queue_p50_s": pct(q, .5),
                "ttft_p50_ms": pct(tt, .5) * 1e3, "ttft_p90_ms": pct(tt, .9) * 1e3, "ttft_p99_ms": pct(tt, .99) * 1e3,
                "itl_p50_ms": pct(allg, .5) * 1e3, "itl_p99_ms": pct(allg, .99) * 1e3, "tpot_p50_ms": pct(tp, .5) * 1e3,
                "tpot_p90_ms": pct(tp, .9) * 1e3, "held_frac": held / max(ntok, 1)})
    runs.append(res)


def crossing(pts, passes, margin):
    """pts sorted by rate; passes(p) bool; margin(p): >=0 pass side, <0 fail side (for interpolation)."""
    if not pts:
        return None, "no data"
    if not passes(pts[0]):
        return pts[0]["rate"], "<"  # fails already at the lowest rate
    for p0, p1 in zip(pts, pts[1:]):
        if not passes(p1):
            m0, m1 = margin(p0), margin(p1)
            if m0 == m1:
                return p0["rate"], "="
            return p0["rate"] + (p1["rate"] - p0["rate"]) * m0 / (m0 - m1), "="
    return pts[-1]["rate"], ">="


groups = defaultdict(list)
for r in runs:
    groups[r["tag"]].append(r)
summary = {"solo": {L: {"ttft_ms": v[0] * 1e3, "tpot_ms": v[1] * 1e3, "t_iter_ms": v[2] * 1e3} for L, v in solo_tab.items()},
           "runs": runs, "per_rep": {}}
for tag, pts in sorted(groups.items()):
    pts.sort(key=lambda p: p["rate"])
    out = {}
    for kk in (7.5, 10):
        for qq in (0.90, 0.99):
            v, rel = crossing(pts, lambda p: p[f"attain_k{kk}"] >= qq, lambda p: p[f"attain_k{kk}"] - qq)
            out[f"goodput_q{int(qq*100)}_k{kk}"] = (v, rel)
    for m in (5, 25):
        lim = lambda p: m * p["T_iter_ms"]
        v1, r1 = crossing(pts, lambda p: p["p99_tbt_ms"] <= lim(p), lambda p: (lim(p) - p["p99_tbt_ms"]) / lim(p))
        v2, r2 = crossing(pts, lambda p: p["queue_p50_s"] < 2.0, lambda p: (2.0 - p["queue_p50_s"]) / 2.0)
        out[f"capacity_m{m}"] = min((v1, r1), (v2, r2), key=lambda t: (t[0] if t[1] != "<" else -1))
    summary["per_rep"][tag] = out

if not a.quiet:
    print("solo:", "  ".join(f"L={L}: TTFT {v['ttft_ms']:.0f} ms TPOT {v['tpot_ms']:.2f} ms T_iter {v['t_iter_ms']:.2f} ms"
                             for L, v in summary["solo"].items()))
    print(f"{'file':44s} {'rate':>5s} {'n':>4s} {'err':>3s} {'att7.5':>6s} {'att10':>6s} {'tok/s':>6s} {'good7.5':>7s} "
          f"{'TTFT50/90/99 ms':>20s} {'ITL50/99 ms':>13s} {'P99TBT':>7s} {'q50 s':>6s} {'held':>5s} integrity(err/zero/cache/short)")
    for r in sorted(runs, key=lambda r: (r["tag"], r["rate"])):
        print(f"{r['file'][:44]:44s} {r['rate']:5.2f} {r['n_win']:4d} {r['n_err']:3d} {r['attain_k7.5']:6.3f} {r['attain_k10']:6.3f} "
              f"{r['tok_s']:6.1f} {r['good_tok_s_k7.5']:7.1f} {r['ttft_p50_ms']:6.0f}/{r['ttft_p90_ms']:6.0f}/{r['ttft_p99_ms']:6.0f} "
              f"{r['itl_p50_ms']:5.1f}/{r['itl_p99_ms']:7.1f} {r['p99_tbt_ms']:7.1f} {r['queue_p50_s']:6.2f} {r['held_frac']*100:4.1f}% "
              f"{r['n_err']}/{r['n_zero_chunk_reqs']}/{r['n_cache_hit']}/{r['n_short']}")
    for tag, out in summary["per_rep"].items():
        print(f"[{tag}] " + "  ".join(f"{k}={rel}{v:.3f}" if v is not None else f"{k}=NA" for k, (v, rel) in out.items()))
if a.json:
    json.dump(summary, open(a.json, "w"), indent=1)
