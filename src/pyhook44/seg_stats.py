"""Per load segment (rate) and rung: window statistics from a pyhook44 bwa.jsonl (12-05, X1 queue-aware replay input).
usage: seg_stats.py <bwa.jsonl> <pk_g.out> [segment ...]   prints n, T_v, T_l, rho_p = bp/dt, rho_d = (bd+yield)/dt, head wait,
decode gap (raw[0] x TPOT SLO is not logged in ms; raw[0] = mean decode gap / TPOT SLO)."""
import collections, json, sys
def segments(bwa, pk):
    W = [json.loads(x) for x in open(bwa)]
    ends = []
    for l in open(pk, errors="ignore"):
        if "rc=0" in l:
            p = l.split(); nm = p[0][p[0].rfind(".r") + 1:] if ".r" in p[0] else p[0].split(".")[-1]
            h, m, s = map(int, p[2].split(":")); ends.append((nm, h * 3600 + m * 60 + s))
    off = ends[-1][1] + 3 - W[-1]["t"]; prev = ends[0][1]; out = {}
    for nm, e in ends:
        out[nm] = [w for w in W if prev <= w["t"] + off < e]; prev = e
    return out
if __name__ == "__main__":
    S = segments(sys.argv[1], sys.argv[2]); want = sys.argv[3:] or list(S)
    for nm in want:
        by = collections.defaultdict(list)
        for w in S.get(nm, []):
            by[w["rung"]].append(w)
        for r, ws in sorted(by.items(), key=lambda x: -len(x[1])):
            c = [w for w in ws if w["cont"] and w.get("tv") and w.get("tl")]
            m = lambda f, xs: sum(map(f, xs)) / len(xs) if xs else float("nan")
            print(f"{nm:5s} {r:6s} n {len(ws):5d} cont {len(c):5d} T_v {m(lambda w: w['tv'], c):.3f} T_l {m(lambda w: w['tl'], c):.3f} "
                  f"rho_p {m(lambda w: w['bp'] / (w['dt'] * 1e3), ws):.3f} rho_d {m(lambda w: (w['bd'] + w.get('yms', 0)) / (w['dt'] * 1e3), ws):.3f} "
                  f"head {m(lambda w: w['head'], ws):8.1f} gap/slo {m(lambda w: w['raw'][0], [w for w in ws if w['raw'][0] is not None]):.3f}")
