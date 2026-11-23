#!/usr/bin/env python3
"""S36 externality matrix. For each pair and round: throttle one tenant at a fixed vf, compare with the no-throttle arm of the
same pair: watts freed, MHz, own and neighbour speed. Batch speed = launches/s; A's = E2E and TTFT medians, plus time per launch.
Usage: analyze_ext.py <dir>"""
import csv, os, re, sys
D = sys.argv[1]


def load(n):
    p = os.path.join(D, n + ".csv")
    r = [{k: float(v) for k, v in x.items() if v != ""} for x in csv.DictReader(open(p))] if os.path.exists(p) else None
    if not r or len(r) < 20:
        return None
    a, b = r[8], r[-1]
    dt = b["t"] - a["t"]
    q = dict(W=(b["mJ"] - a["mJ"]) / 1e3 / dt, mhz=sum(x["mhz"] for x in r[8:]) / len(r[8:]))
    q["cap"] = 100 * sum(int(x["reasons"]) & 0x84 != 0 for x in r[8:]) / len(r[8:])
    for k in a:
        if k.startswith("launch_"):
            n2 = k[7:]
            dl = b[k] - a[k]
            q[n2] = dl / dt
            q["t_" + n2] = sum(b[f"b{c}_{n2}"] - a[f"b{c}_{n2}"] for c in range(3)) / max(dl, 1) / 1e3
    p = os.path.join(D, n + ".bench.log")
    if os.path.exists(p):
        s = open(p).read()
        for key, pat in (("e2e", r"Median E2E Latency \(ms\):\s+([\d.]+)"), ("ttft", r"Median TTFT \(ms\):\s+([\d.]+)")):
            m = re.search(pat, s)
            q[key] = float(m[1]) if m else None
    return q


def pct(x, y):
    return 100 * (x / y - 1) if x and y else float("nan")


for nm in ("soloG", "soloH", "soloL", "soloA"):
    q = load(nm)
    if q:
        print(nm, {k: round(v, 1) if v is not None else None for k, v in q.items()})
PAIRS = {"GH": ("G", "H", "g", "h"), "GL": ("G", "H", "g", "h"), "AG": ("A", "G", "a", "g"), "AH": ("A", "H", "a", "h")}
print("\npair rd | none W MHz cap% | throttled | W freed MHz | own % | neighbour % | neighbour % per 100 W | own loss per neighbour gain")


def speed(q, base, n):
    if n == "A":
        return -pct(q.get("e2e"), base.get("e2e"))  # positive = faster
    return pct(q[n], base[n])


for pair, (x, y, cx, cy) in PAIRS.items():
    for rd in "12":
        base = load(f"{pair}_n_{rd}")
        if not base:
            continue
        head = f"{pair} {rd} | {base['W']:.0f} W {base['mhz']:.0f} {base['cap']:.0f}%"
        for own, oth, c in ((x, y, cx), (y, x, cy)):
            q = load(f"{pair}_{c}_{rd}")
            if not q:
                continue
            fr = base["W"] - q["W"]
            so, sn = speed(q, base, own), speed(q, base, oth)
            extra = f" A e2e {base.get('e2e')}→{q.get('e2e')} ttft {base.get('ttft')}→{q.get('ttft')} tA {base.get('t_A', 0):.2f}→{q.get('t_A', 0):.2f}" if "A" in (own, oth) else ""
            print(f"{head} | {own} | {fr:4.0f} W {q['mhz']:.0f} | {so:6.1f} | {sn:6.1f} | {100 * sn / fr if abs(fr) > 5 else float('nan'):6.1f} | {abs(so) / sn if sn > 0.5 else float('nan'):5.1f}{extra}")
