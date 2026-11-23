# pdm_an.py -- summarize pdm.py outputs (m1m2.jsonl, experts.jsonl, m3.jsonl, ncu csv) into markdown tables.
# usage: python3 pdm_an.py <result_dir> [--ncu ncu.csv --weights m4_weights.jsonl --m4experts m4_experts.jsonl]
import sys, json, statistics, collections, csv, argparse, os


def rd(p):
    if not os.path.exists(p):
        return []
    return [json.loads(l) for l in open(p) if l.strip()]


def med(x):
    return statistics.median(x) if x else float("nan")


def rng(x):
    return (min(x), max(x)) if x else (float("nan"), float("nan"))


def m1(d):
    R = rd(os.path.join(d, "m1m2.jsonl"))
    bad = sum(1 for r in R if r.get("qa_ok") == 0)
    print(f"\nrecords {len(R)}, queue-ahead invalid {bad}")
    g = collections.defaultdict(list)
    for r in R:
        if r.get("qa_ok", 1) == 0:
            continue
        g[(r["kind"], r["bs"], r["c"], r["n"])].append(r)
    clk = [r["gpu"].get("sm") for r in R if r.get("gpu") and r["gpu"].get("sm")]
    if clk:
        print(f"SM clock during timed rounds: median {med(clk)} MHz, min {min(clk)}, max {max(clk)}")
    out = {}
    for bs in sorted({k[1] for k in g if k[0] == "m1"}):
        gd = [r["total"] for r in g.get(("graph_decode", bs, 0, 0), [])]
        print(f"\n### bs={bs}  graph DECODE (production, CPU launch incl.) median {med(gd):.2f} ms  range {rng(gd)[0]:.2f}-{rng(gd)[1]:.2f}  n={len(gd)}")
        print("| n | step GPU ms (med) | range | Δ vs n=0 | linear (qkv+o+MoE) | Δlinear | MoE | attn | other in layer | outside layers | eager wall | n reps |")
        print("|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|")
        base = None; basel = None; tp = None; ok = True
        for n in sorted({k[3] for k in g if k[0] == "m1" and k[1] == bs}):
            rs = g[("m1", bs, 0, n)]
            tot = [r["total"] for r in rs]
            lin = [r["keys"]["qkv"] + r["keys"]["o"] + r["keys"]["mlp"] for r in rs]
            moe = [r["keys"]["mlp"] for r in rs]
            att = [r["keys"]["attn"] for r in rs]
            lay = [r["keys"]["layer"] for r in rs]
            oth = [r["keys"]["layer"] - (r["keys"]["qkv"] + r["keys"]["o"] + r["keys"]["mlp"] + r["keys"]["attn"]) for r in rs]
            outl = [r["total"] - r["keys"]["layer"] for r in rs]
            ew = [r["total"] for r in g.get(("eager_wall", bs, 0, n), [])]
            if base is None:
                base, basel = med(tot), med(lin)
            inc = med(tot) / base - 1
            if ok and inc < 0.05:
                tp = n
            elif inc >= 0.05:
                ok = False
            out[(bs, n)] = dict(tot=med(tot), lin=med(lin), att=med(att), moe=med(moe))
            lo, hi = rng(tot)
            print(f"| {n} | {med(tot):.2f} | {lo:.2f}-{hi:.2f} | {inc*100:+.1f}% | {med(lin):.2f} | {(med(lin)/basel-1)*100:+.1f}% | {med(moe):.2f} | {med(att):.2f} | {med(oth):.2f} | {med(outl):.2f} | {med(ew):.1f} | {len(tot)} |")
        print(f"\nturning point bs={bs}: largest n with step +<5% (monotone from n=0): {tp}")
        out[(bs, "tp")] = tp
        out[(bs, "graph")] = med(gd)
    # M2 rows
    m2 = sorted({k for k in g if k[0] == "m2"})
    if m2:
        print("\n### M2 mixed step with cached prefill context (attention = one fused FA3 extend kernel per layer)")
        print("| bs | c (cached) | n (chunk) | step GPU ms | range | attn ms (48 layers) | attn − attn(n=0) | share of step | linear ms |")
        print("|--:|--:|--:|--:|--:|--:|--:|--:|--:|")
        for k in m2:
            rs = g[k]; bs, c, n = k[1], k[2], k[3]
            tot = [r["total"] for r in rs]; att = [r["keys"]["attn"] for r in rs]
            lin = [r["keys"]["qkv"] + r["keys"]["o"] + r["keys"]["mlp"] for r in rs]
            a0 = out.get((bs, 0), {}).get("att", float("nan"))
            lo, hi = rng(tot)
            print(f"| {bs} | {c} | {n} | {med(tot):.2f} | {lo:.2f}-{hi:.2f} | {med(att):.2f} | {med(att)-a0:.2f} | {(med(att)-a0)/med(tot)*100:.1f}% | {med(lin):.2f} |")
        # also c=0 rows from m1 for the same bs
    return out


def experts(d):
    R = rd(os.path.join(d, "experts.jsonl"))
    if not R:
        return
    print("\n### MoE experts activated per layer (mean over 48 layers, of 128)")
    print("| corpus | bs | n | decode rows | prefill rows | union | extra experts vs decode-only | ")
    print("|--|--:|--:|--:|--:|--:|--:|")
    for r in R:
        print(f"| {r['corpus']} | {r['bs']} | {r['n']} | {r['mean_dec']:.1f} | {r['mean_pre']:.1f} | {r['mean_union']:.1f} | {r['mean_union']-r['mean_dec']:+.1f} ({(r['mean_union']/r['mean_dec']-1)*100:+.0f}%) |")


def m3(d, m1o):
    R = rd(os.path.join(d, "m3.jsonl"))
    if not R:
        return
    bad = sum(1 for r in R if r["qa_ok"] == 0)
    print(f"\nM3 records {len(R)}, queue-ahead invalid {bad}")
    g = collections.defaultdict(list)
    for r in R:
        if r["qa_ok"] == 0:
            continue
        g[(r["kind"], r["bs"], r["c"], r["n"], r["prio"])].append(r)
    Dal = {k[1]: k for k in g if k[0] == "D"}
    Pal = {(k[2], k[3]): k for k in g if k[0] == "P"}
    print("\n### attention alone (sum over 48 layers, ms; median [range])")
    for bs, k in sorted(Dal.items()):
        x = [r["d"] for r in g[k]]
        print(f"- decode attn bs={bs}: {med(x):.3f} [{min(x):.3f}-{max(x):.3f}]")
    for cn, k in sorted(Pal.items()):
        x = [r["p"] for r in g[k]]
        print(f"- prefill attn c={cn[0]} n={cn[1]}: {med(x):.3f} [{min(x):.3f}-{max(x):.3f}]")
    print("\n| bs | c | n | stream prio | D alone | P alone | solo wait Σmax(P−D,0) | concurrent span | D in concurrent | wait Σ(join−D_end) | range | D slowdown | span − D alone | wait / graph decode step | wait / eager n=0 step | wait / mixed step (same n, c=0) |")
    print("|--:|--:|--:|--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|")
    for k in sorted(k for k in g if k[0] == "C"):
        _, bs, c, n, pr = k
        rs = g[k]
        da = g[Dal[bs]]; pa = g[Pal[(c, n)]]
        dA = med([r["d"] for r in da]); pA = med([r["p"] for r in pa])
        # solo wait from per-layer medians
        nl = len(da[0]["lay"])
        dl = [med([r["lay"][i]["d"] for r in da]) for i in range(nl)]
        pl = [med([r["lay"][i]["p"] for r in pa]) for i in range(nl)]
        solo = sum(max(p - q, 0) for p, q in zip(pl, dl))
        span = [r["span"] for r in rs]; dc = [r["d"] for r in rs]
        wait = [r["span"] - r["d"] for r in rs]
        gd = m1o.get((bs, "graph"), float("nan")) if m1o else float("nan")
        e0 = m1o.get((bs, 0), {}).get("tot", float("nan")) if m1o else float("nan")
        mx = m1o.get((bs, n), {}).get("tot", float("nan")) if (m1o and c == 0) else float("nan")
        lo, hi = rng(wait)
        print(f"| {bs} | {c} | {n} | {pr} | {dA:.2f} | {pA:.2f} | {solo:.2f} | {med(span):.2f} | {med(dc):.2f} | {med(wait):.2f} | {lo:.2f}-{hi:.2f} | {(med(dc)/dA-1)*100:+.0f}% | {med(span)-dA:.2f} | {med(wait)/gd*100:.1f}% | {med(wait)/e0*100:.1f}% | {med(wait)/mx*100:.1f}% |")


def ncu(path, wpath, epath):
    rows = list(csv.reader(open(path)))
    # ncu --csv --page raw: header row, units row, then data
    hi = next(i for i, r in enumerate(rows) if "Kernel Name" in r)
    H = rows[hi]; data = rows[hi + 2:]
    ix = {h: i for i, h in enumerate(H)}
    def f(r, k):
        try:
            return float(r[ix[k]].replace(",", ""))
        except Exception:
            return float("nan")
    nv = next((i for i, h in enumerate(H) if h.startswith("thread Domain")), None)
    ks = []
    for r in data:
        if len(r) < len(H):
            continue
        ks.append(dict(name=r[ix["Kernel Name"]], rd=f(r, "dram__bytes_read.sum"), wr=f(r, "dram__bytes_write.sum"),
                       t=f(r, "gpu__time_duration.sum"), nvtx=r[nv] if nv is not None else ""))
    print(f"\nncu kernels: {len(ks)} (units row: {rows[hi+1][ix['dram__bytes_read.sum']]}, {rows[hi+1][ix['gpu__time_duration.sum']]})")
    agg = collections.defaultdict(lambda: [0, 0.0, 0.0, 0.0])
    for k in ks:
        a = agg[k["name"][:90]]; a[0] += 1; a[1] += k["rd"]; a[2] += k["wr"]; a[3] += k["t"]
    tot_t = sum(a[3] for a in agg.values())
    print("| kernel | count | DRAM read | DRAM write | time | time share |")
    print("|--|--:|--:|--:|--:|--:|")
    for nm, a in sorted(agg.items(), key=lambda x: -x[1][3])[:15]:
        print(f"| `{nm}` | {a[0]} | {a[1]:.4g} | {a[2]:.4g} | {a[3]:.4g} | {a[3]/tot_t*100:.1f}% |")
    return ks


def m3_bimodal(d):
    """per layer, concurrent decode attention is either ~alone (got SMs) or ~P_i (waited for prefill CTAs):
    fraction of layers with d < 1.5x the decode-alone per-layer median, per rep."""
    R = rd(os.path.join(d, "m3.jsonl"))
    if not R:
        return
    g = collections.defaultdict(list); Dl = collections.defaultdict(list)
    for r in R:
        if r["qa_ok"] == 0:
            continue
        if r["kind"] == "C":
            g[(r["bs"], r["c"], r["n"], r["prio"])].append(r)
        if r["kind"] == "D":
            Dl[r["bs"]].append(r)
    dal = {bs: [med([r["lay"][i]["d"] for r in v]) for i in range(len(v[0]["lay"]))] for bs, v in Dl.items()}
    print("\n### M3 per-layer bimodality: share of layers where concurrent decode attn < 1.5x alone (median [min-max] over reps)")
    print("| bs | c | n | prio | same |")
    print("|--:|--:|--:|--:|--:|")
    for k in sorted({k[:3] for k in g}):
        out = []
        for pr in ("prio", "same"):
            fr = [sum(1 for i, x in enumerate(r["lay"]) if x["d"] < 1.5 * dal[k[0]][i]) / len(r["lay"]) for r in g[k + (pr,)]]
            out.append("%.0f%% [%.0f-%.0f]" % (med(fr) * 100, min(fr) * 100, max(fr) * 100))
        print(f"| {k[0]} | {k[1]} | {k[2]} | {out[0]} | {out[1]} |")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("d")
    ap.add_argument("--ncu")
    a = ap.parse_args()
    o = m1(a.d)
    experts(a.d)
    m3(a.d, o)
    m3_bimodal(a.d)
    if a.ncu:
        ncu(a.ncu, None, None)
