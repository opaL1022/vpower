# pdm_art.py -- tables for pdm.py --vp-mode art / m1art outputs.
# usage: python3 pdm_art.py <dir> [--m1 <dir with m1m2.jsonl>]
import json, collections, statistics, os, sys, argparse


def rd(p):
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


med = statistics.median


def turning(d):
    R = [r for r in rd(os.path.join(d, "m1m2.jsonl"))]
    if not R:
        return
    g = collections.defaultdict(list)
    for r in R:
        if r.get("qa_ok", 1) == 0:
            continue
        g[(r["kind"], r["bs"], r["n"])].append(r)
    print("\n### M1 turning points (step = whole step; lin = linear-layer increment / step(0))")
    print("| bs | graph DECODE ms | eager n=0 ms | +5% (step) | +10% (step) | +5% (lin) | +10% (lin) | free prefill tok/s @5% lin | @10% lin |")
    print("|--:|--:|--:|--:|--:|--:|--:|--:|--:|")
    rows = {}
    for bs in sorted({k[1] for k in g if k[0] == "m1"}):
        ns = sorted({k[2] for k in g if k[0] == "m1" and k[1] == bs})
        st = {n: med([r["total"] for r in g[("m1", bs, n)]]) for n in ns}
        li = {n: med([r["keys"]["qkv"] + r["keys"]["o"] + r["keys"]["mlp"] for r in g[("m1", bs, n)]]) for n in ns}
        gd = med([r["total"] for r in g[("graph_decode", bs, 0)]])
        def tp(f, th):
            best = 0
            for n in ns[1:]:
                if f(n) < th:
                    best = n
                else:
                    break
            return best
        t5 = tp(lambda n: st[n] / st[0] - 1, 0.05); t10 = tp(lambda n: st[n] / st[0] - 1, 0.10)
        l5 = tp(lambda n: (li[n] - li[0]) / st[0], 0.05); l10 = tp(lambda n: (li[n] - li[0]) / st[0], 0.10)
        thr = lambda n: (n / ((st[0] + li[n] - li[0]) / 1e3)) if n else 0
        print(f"| {bs} | {gd:.2f} | {st[0]:.2f} | {t5} | {t10} | {l5} | {l10} | {thr(l5):.0f} | {thr(l10):.0f} |")
        rows[bs] = (st, li, gd)
    print("\n| bs | n | step ms | Δstep | linear ms | Δlin/step(0) | attn ms | MoE/FFN ms | µs per prefill token | vs graph DECODE |")
    print("|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|")
    for bs, (st, li, gd) in rows.items():
        for n in sorted(st):
            rs = g[("m1", bs, n)]
            att = med([r["keys"]["attn"] for r in rs]); mlp = med([r["keys"]["mlp"] for r in rs])
            lo, hi = min(r["total"] for r in rs), max(r["total"] for r in rs)
            print(f"| {bs} | {n} | {st[n]:.2f} [{lo:.2f}-{hi:.2f}] | {(st[n]/st[0]-1)*100:+.1f}% | {li[n]:.2f} | {(li[n]-li[0])/st[0]*100:+.1f}% | {att:.2f} | {mlp:.2f} | {((st[n]-st[0])/n*1e3) if n else 0:.1f} | {(st[n]/gd-1)*100:+.0f}% |")


def attn(d):
    R = rd(os.path.join(d, "art_attn.jsonl"))
    if not R:
        return
    g = collections.defaultdict(list)
    bad = 0
    for r in R:
        if not r["qa_ok"]:
            bad += 1; continue
        g[(r["bs"], r["n"], r["variant"])].append(r["total"])
    print(f"\n### attention: fused (mixed-batch FA3 extend) vs split (decode via DECODE path + prefill via prefill-only extend), 48/36 layers, ms (median [min-max]); invalid {bad}")
    print("| bs | n | D alone | fused | fused − D | split | split − D | fused − split |")
    print("|--:|--:|--:|--:|--:|--:|--:|--:|")
    for bs, n in sorted({k[:2] for k in g}):
        m = {v: med(g[(bs, n, v)]) for v in ("D", "fused", "split", "P") if g.get((bs, n, v))}
        rg = lambda v: f"[{min(g[(bs,n,v)]):.2f}-{max(g[(bs,n,v)]):.2f}]"
        sp = f"{m['split']:.2f} {rg('split')}" if "split" in m else "—"
        print(f"| {bs} | {n} | {m['D']:.2f} | {m['fused']:.2f} {rg('fused')} | {m['fused']-m['D']:+.2f} | {sp} | "
              f"{(m['split']-m['D']) if 'split' in m else 0:+.2f} | {(m['fused']-m['split']) if 'split' in m else 0:+.2f} |")
    K = rd(os.path.join(d, "art_kern.jsonl"))
    F = rd(os.path.join(d, "art_fa.jsonl"))
    print("\nFA3 call args (layer 0) and kernels:")
    for f, k in zip(F, K):
        c = f["calls"][0] if f["calls"] else {}
        ks = "; ".join(f"{x['name'].split('<')[0].split('::')[-1] if 'FlashAttnFwdCombine' not in x['name'] else 'FlashAttnFwdCombine'} {x['us']:.1f}us" for x in k["kernels"])
        if f["n"] in (0, 16, 256, 512, 2048):
            print(f"- bs={f['bs']} n={f['n']} {f['variant']}: max_seqlen_q={c.get('max_seqlen_q')} num_splits={c.get('num_splits')} sched_meta={c.get('sched')} | {ks}")


def moe(d):
    R = rd(os.path.join(d, "art_moe.jsonl"))
    if not R:
        return
    C = {(r["bs"], r["n"]): r for r in rd(os.path.join(d, "art_moecfg.jsonl"))}
    g = collections.defaultdict(list)
    for r in R:
        if r["qa_ok"]:
            g[(r["bs"], r["n"], r["variant"])].append(r["total"])
    print("\n### MoE replay (48 layers, ms; median [min-max]); Δ vs decode-only split into coverage (same config) and config/padding")
    print("| bs | n | M | BLOCK_M mix／dec | padded rows mix／with dec cfg／dec-only (layer mean) | dec-only | mix, dec config | mix, default | Δtotal | Δcoverage | Δconfig |")
    print("|--:|--:|--:|--|--|--:|--:|--:|--:|--:|--:|")
    for bs, n in sorted({k[:2] for k in g}):
        c = C.get((bs, n), {})
        dec = med(g[(bs, n, "dec_only")]); mixd = med(g[(bs, n, "mix_default")])
        mdc = med(g[(bs, n, "mix_deccfg")]) if g.get((bs, n, "mix_deccfg")) else mixd
        rg = lambda v: f"[{min(g[(bs,n,v)]):.2f}-{max(g[(bs,n,v)]):.2f}]" if g.get((bs, n, v)) else ""
        pm = statistics.mean(p[0] for p in c["pad_mix_default"]); pmd = statistics.mean(p[0] for p in c["pad_mix_deccfg"])
        pdd = statistics.mean(p[0] for p in c["pad_dec"]); real = statistics.mean(p[1] for p in c["pad_mix_default"])
        print(f"| {bs} | {n} | {c['M']} | {c['cfg_mix']['BLOCK_SIZE_M']}／{c['cfg_dec']['BLOCK_SIZE_M']} | {pm:.0f}／{pmd:.0f}／{pdd:.0f} (real {real:.0f}) | {dec:.2f} {rg('dec_only')} | {mdc:.2f} {rg('mix_deccfg')} | {mixd:.2f} {rg('mix_default')} | {mixd-dec:+.2f} | {mdc-dec:+.2f} | {mixd-mdc:+.2f} |")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("d"); a = ap.parse_args()
    turning(a.d); attn(a.d); moe(a.d)
