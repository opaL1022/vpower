"""a4_an.py -- tables for the A4 microbench (a4_share.cu) and the MoE S/M gate (x3_graphpd.py X3G_MOE_ONLY=1).
usage: python3 a4_an.py <a4 job dir> [<x3g gate log>]
  a4 job dir: full_dg4.csv, s_dg5.csv, gpu.csv, ncu_<arm>.csv (from jobs/zk6.job.sh)
Per arm: median over reps of each rep's steady-state median, and the range over reps.
E (same definition as X3 cont. 8 A): S arms  E = t_D132/period_dec + t_P132/period_pre;
                                     M / C   E = (t_D132 + t_P132)/period   (one launch finishes both)."""
import csv, datetime, os, re, statistics, sys
from collections import defaultdict

d = sys.argv[1]
def rows(fn):
    p = os.path.join(d, fn)
    if not os.path.exists(p): return []
    return list(csv.DictReader(l for l in open(p) if not l.startswith("check")))
gpu = []
for r in csv.reader(open(os.path.join(d, "gpu.csv"))):
    try: gpu.append((datetime.datetime.strptime(r[0].strip(), "%Y/%m/%d %H:%M:%S.%f").timestamp(), float(r[1].split()[0]), float(r[2].split()[0])))
    except Exception: pass

def agg(rs):
    A = defaultdict(lambda: defaultdict(list))
    for r in rs:
        a = A[r["arm"]]
        for k in ("dec_us", "pre_us", "period_d_us", "period_p_us", "mc_per_it", "self_per_it"): a[k].append(float(r[k]))
        w0, w1 = float(r["wall0"]), float(r["wall1"])
        s = [g for g in gpu if w0 + 0.3 <= g[0] <= w1]
        if s: a["mhz"].append(statistics.median(g[1] for g in s)); a["w"].append(statistics.mean(g[2] for g in s))
        a["ok"].append(r["ok"])
    return A
def ncu(arm):
    p = os.path.join(d, f"ncu_{arm}.csv")
    if not os.path.exists(p):
        v = [x for x in (ncu1(os.path.join(d, f"ncu_{arm}_{i}.csv")) for i in (1, 2, 3)) if x]
        return statistics.median(v) if v else None
    return ncu1(p)
def ncu1(p):
    if not os.path.exists(p): return None
    h = None; rd = 0.0; n = 0
    for r in csv.reader(open(p)):
        if r and r[0] == "ID": h = r; continue
        if h and len(r) == len(h) and r[0].isdigit():
            x = dict(zip(h, r)); rd += float(x["dram__bytes_read.sum"].replace(",", "")); n += 1
    return rd / 1e6 if n else None

A = agg(rows("full_dg4.csv") or rows("full.csv")); A5 = agg(rows("s_dg5.csv"))
med = lambda v: statistics.median(v) if v else float("nan")
rng = lambda v: (max(v) - min(v)) if v else float("nan")
tD, tP = med(A["D132"]["period_d_us"]), med(A["P132"]["period_d_us"])
print(f"refs: D132 {tD:.1f} us, P132 {tP:.1f} us (period, whole GPU)")
def E(arm, a):
    if arm.startswith("S_"): return tD / med(a["period_d_us"]) + tP / med(a["period_p_us"])
    if arm == "M132" or arm.startswith("C"): return (tD + tP) / med(a["period_d_us"])
    return float("nan")
BS = (ncu("S_dis") or float("nan")); BM = ncu("M132") or float("nan")
print("| arm | decode us (range) | prefill us (range) | period us | E | DRAM read MB (ncu, 1 launch) | multicast catch | SM MHz | W | check |")
print("|--|--:|--:|--:|--:|--:|--:|--:|--:|--|")
order = ["D132", "P132", "M132", "Dg", "Pg", "S_dis", "S_ali"] + [f"C{k}_{m}" for k in (2, 3, 4) for m in ("ctl", "nowait", "lock", "lock2", "lockL")]
for arm in order:
    if arm not in A: continue
    a = A[arm]
    dec = a["dec_us"] if any(a["dec_us"]) else None; pre = a["pre_us"] if any(a["pre_us"]) else None
    per = a["period_d_us"]
    b = ncu(arm)
    if arm == "S_dis": b = BS
    mc, sf = med(a["mc_per_it"]), med(a["self_per_it"])
    catch = f"{mc / (mc + sf) * 100:.1f}%" if arm.startswith("C") and mc + sf > 0 else ""
    f = lambda v: f"{med(v):.1f} ({rng(v):.1f})" if v else "—"
    print(f"| {arm} | {f(dec)} | {f(pre)} | {med(per):.1f}{' / ' + format(med(a['period_p_us']), '.1f') if arm.startswith('S_') else ''} | {E(arm, a):.3f} | "
          f"{'' if b is None else format(b, '.0f')} | {catch} | {med(a['mhz']):.0f} | {med(a['w']):.0f} | {'/'.join(sorted(set(a['ok'])))} |")
print()
print("DG=5 (decode 40 SM) S arms:")
for arm in ("Dg", "Pg", "S_dis", "S_ali"):
    if arm in A5:
        a = A5[arm]; print(f"  {arm}: dec {med(a['dec_us']):.1f} pre {med(a['pre_us']):.1f} periods {med(a['period_d_us']):.1f}/{med(a['period_p_us']):.1f}"
                           f" E {E(arm, a) if arm.startswith('S_') else float('nan'):.3f} MHz {med(a['mhz']):.0f} W {med(a['w']):.0f}")
print()
sd = A["S_dis"]
for arm in [x for x in order if x.startswith("C") and x in A]:
    a = A[arm]; b = ncu(arm)
    print(f"{arm}: decode {100 * (med(a['dec_us']) / med(sd['dec_us']) - 1):+.0f}% vs S_dis, prefill {100 * (med(a['pre_us']) / med(sd['pre_us']) - 1):+.0f}%, "
          f"bytes {'' if b is None else format(100 * (b / BS - 1), '+.0f') + '%'}, share of M's byte saving "
          f"{'' if b is None else format((BS - b) / (BS - BM) * 100, '.0f') + '%'}; decode vs M {100 * (med(a['dec_us']) / med(A['M132']['dec_us']) - 1):+.0f}%")
if len(sys.argv) > 2:   # MoE gate (real fused_moe)
    G = defaultdict(lambda: defaultdict(list))
    for l in open(sys.argv[2]):
        if not l.startswith("arm,"): continue
        p = l.strip().split(","); lab = p[1]; kv = dict(x.split("=", 1) for x in p[3:] if "=" in x)
        for k, v in kv.items():
            try: G[lab][k].append(float(v))
            except ValueError: pass
    d132 = med(G["dec132"]["dec132_span_ms"]); p132 = med(G["pre132"]["pre132_span_ms"])
    es = [d132 / x + p132 / y for x, y in zip(G["S"]["dec48_span_ms"], G["S"]["pre84_span_ms"])]
    em = [(d132 + p132) / x for x in G["M"]["mix132_span_ms"]]
    print(f"\nMoE gate (fused_moe): E_S {med(es):.3f} [{min(es):.3f}-{max(es):.3f}], E_M {med(em):.3f} [{min(em):.3f}-{max(em):.3f}], M/S {med(em) / med(es) - 1:+.1%}; "
          f"decode per layer S {med(G['S']['dec48_span_ms']):.3f} ms vs M {med(G['M']['mix132_span_ms']):.3f} ms vs alone@40 {med(G['dec40']['dec48_span_ms']):.3f} ms")
