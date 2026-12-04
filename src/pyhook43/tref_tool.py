"""Reference table + offline replay of the 12-05 busy-time T (same bwa_tref.window_T the server uses).
  build : tref_tool.py build <steplog.jsonl> <phases.json> <out_table.json>
          table from the EVEN solo windows (cont=False) of phases D / P: decode step ms per bs (>=5 steps),
          prefill per-layer ms per call ntok (>=40 layer intervals); median per size
  replay: tref_tool.py replay <steplog.jsonl> <phases.json> <table.json>
          T on the ODD solo windows (held out: expect ~1) and on the mixed phase M (contended windows: expect 0.3..1.1),
          decode busy fraction (sum busy / sum window time) in solo decode vs mixed, out-of-table counts
  bound : tref_tool.py bound <old bwa.jsonl> <table.json> [bs_guess]
          lower bound on T for old logs without busy time (busy <= dt): T_l >= (np/dt)/ref_rate(2048), T_v >= (nd/dt)/ref_rate(bs)
"""
import json
import statistics as S
import sys

from bwa_tref import RefTable, window_T

NL = 48
MINP = 40


def rows(path):
    for ln in open(path):
        try:
            yield json.loads(ln)
        except Exception:
            pass


def in_ph(t, p, key0="t0", key1="t1"):
    return p[key0] <= t <= p[key1]


def q(xs):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    return dict(n=len(xs), p10=round(xs[len(xs) // 10], 3), med=round(S.median(xs), 3), p90=round(xs[(9 * len(xs)) // 10], 3))


def build(sl, phf, out):
    ph = {p["name"]: p for p in json.load(open(phf))}
    dec, pre = {}, {}
    for k, r in enumerate(rows(sl)):
        if r["cont"] or k % 2:
            continue
        if in_ph(r["t"], ph["D"]):
            for b, ms in r["d"]:
                dec.setdefault(b, []).append(ms)
        if in_ph(r["t"], ph["P"]):
            for n, ms in r["l"]:
                pre.setdefault(n, []).append(ms)
    D = {b: S.median(v) for b, v in dec.items() if len(v) >= 5 and b > 0}
    P = {n: S.median(v) for n, v in pre.items() if len(v) >= MINP and n > 0}
    meta = dict(src="even solo windows of D / P", n_dec={b: len(dec[b]) for b in D}, n_pre={n: len(pre[n]) for n in P},
                dropped_dec={b: len(v) for b, v in dec.items() if b not in D}, dropped_pre={n: len(v) for n, v in pre.items() if n not in P})
    json.dump(dict(dec=D, pre=P, meta=meta), open(out, "w"), indent=1)
    print("TABLE decode step ms:", {b: round(D[b], 3) for b in sorted(D)})
    print("TABLE prefill per-layer ms:", {n: round(P[n], 4) for n in sorted(P)})
    print("TABLE prefill solo tok/s:", {n: round(n / (NL * P[n] / 1e3)) for n in sorted(P)})
    print("TABLE dropped (too few samples):", meta["dropped_dec"], meta["dropped_pre"])


def replay(sl, phf, tf):
    ph = {p["name"]: p for p in json.load(open(phf))}
    ref = RefTable.load(tf)
    acc = {}
    for k, r in enumerate(rows(sl)):
        wt = window_T(r["d"], r["l"], ref)
        rawd = sum(x for _, x in r["d"]); rawp = sum(x for _, x in r["l"])   # busy regardless of table coverage
        for name, p in ph.items():
            if name in ("D", "P") and not r["cont"] and k % 2 == 0:
                continue   # solo windows used to build the table

            if name == "M":
                if not in_ph(r["t"], p, "mix0", "mix1"):
                    continue
            elif not in_ph(r["t"], p):
                continue
            a = acc.setdefault((name, r["cont"]), dict(tv=[], tl=[], bd=0.0, bp=0.0, dt=0.0, nw=0, miss_d=0, miss_p=0, dwin=0))
            a["tv"].append(wt["tv"]); a["tl"].append(wt["tl"]); a["bp"] += rawp; a["dt"] += r["dt"] * 1e3; a["nw"] += 1
            a["miss_d"] += wt["miss_d"]; a["miss_p"] += wt["miss_p"]
            if r["d"]:
                a["bd"] += rawd; a["dwin"] += r["dt"] * 1e3
    for (name, cont), a in sorted(acc.items()):
        print(f"REPLAY {name} cont={cont} windows {a['nw']}: T_v {q(a['tv'])} T_l {q(a['tl'])} "
              f"decode busy/window-time {a['bd'] / a['dwin'] if a['dwin'] else None} prefill busy/time {a['bp'] / a['dt'] if a['dt'] else None} "
              f"out-of-table d {a['miss_d']} p {a['miss_p']}")


def bound(old, tf, bs=45):
    ref = RefTable.load(tf)
    rl = ref.pre(2048); rd = ref.dec(int(bs))
    if rl is None or rd is None:
        print(f"BOUND {old}: size outside the table (prefill 2048 {rl}, decode bs{bs} {rd}) -> skipped"); return
    rate_l = 2048 / (NL * rl / 1e3); rate_d = int(bs) / (rd / 1e3)
    tl, tv = [], []
    for r in rows(old):
        if not r.get("cont"):
            continue
        tl.append((r["np"] / r["dt"]) / rate_l); tv.append((r["nd"] / r["dt"]) / rate_d)
    print(f"BOUND {old}: ref 2048 prefill {rate_l:.0f} tok/s, decode bs{bs} {rate_d:.0f} tok/s; contended windows {len(tl)}: "
          f"T_l >= {q(tl)}  T_v >= {q(tv)} (bs assumed)")


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "build":
        build(*sys.argv[2:5])
    elif c == "replay":
        replay(*sys.argv[2:5])
    else:
        bound(*sys.argv[2:])
