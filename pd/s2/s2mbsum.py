#!/usr/bin/env python3
"""s2mbsum.py <data-dir> -- summarise stage-2 microbench outputs (pdserver --bench) into markdown tables.
C: prefill slowdown vs decode B; A: tail0/tail16/nolog decode p99/max vs unit; K: KV get; R: PD_PARAMS section-1 sweep."""
import glob, os, re, sys
from collections import defaultdict

d = sys.argv[1]
HDR = re.compile(r"bench B=(\d+) L0=(\d+) LP=(\d+) .*decode alone p50/p99 ([\d.]+)/([\d.]+)")
PU = re.compile(r"pu=\s*(\d+) \| prefill alone\s+(\d+) tok/s, concurrent\s+(\d+) tok/s \(x([\d.]+)\) \| decode concurrent p50/p90/p99/max\s+([\d.]+)/\s*([\d.]+)/\s*([\d.]+)/\s*([\d.]+) ms \(x([\d.]+)\) >87ms (\d+) >200ms (\d+) of (\d+)")
S2 = re.compile(r"pu=\s*(\d+) \| stage2: thr ([\d.]+) ms: >thr (\d+) \| prompts during decode (\d+) \| unit\(alone\) ([\d.]+) ms")
KV = re.compile(r"kv LP=(\d+) \(([\d.]+) MiB\) pu=(\d+) \| get alone p50/max ([\d.]+)/([\d.]+) ms .*set alone p50 ([\d.]+) ms \| get while decode B=(\d+) runs p50/p90/max ([\d.]+)/([\d.]+)/([\d.]+) ms .*decode p50/p99 ([\d.]+)/([\d.]+)")


def parse(fn):
    hdr, rows, s2 = None, {}, {}
    for l in open(fn):
        m = HDR.search(l)
        if m: hdr = m.groups()
        m = PU.search(l)
        if m: rows[int(m.group(1))] = m.groups()
        m = S2.search(l)
        if m: s2[int(m.group(1))] = m.groups()
    return hdr, rows, s2


def mean(xs): return sum(xs) / len(xs)


def reps(pat):
    out = {}
    for fn in sorted(glob.glob(os.path.join(d, pat))):
        out[re.search(r"_r(\d+)\.txt$", fn).group(1)] = parse(fn)
    return out


print("## C. prefill 吞吐倍率 vs decode B（ctx 2048、LP 2048、tail 16；兩次重複 r1/r2）")
print("| decode B | decode 單獨 ms | pu | prefill 單獨 tok/s | 並行 tok/s | prefill 變慢 ×(r1/r2) | decode 並行 p50 ms | decode 變慢 × |")
print("|--:|--:|--:|--:|--:|--|--:|--:|")
for B in (1, 2, 4, 8, 16, 32):
    R = reps(f"s2mbC_B{B}_r*.txt")
    if not R: continue
    for pu in (256, 512, 1024):
        rs = [R[k][1][pu] for k in sorted(R) if pu in R[k][1]]
        if not rs: continue
        da = mean([float(R[k][0][3]) for k in sorted(R)])
        print(f"| {B} | {da:.2f} | {pu} | {mean([float(r[1]) for r in rs]):.0f} | {mean([float(r[2]) for r in rs]):.0f} | "
              f"{'/'.join(r[3] for r in rs)} | {mean([float(r[4]) for r in rs]):.1f} | {mean([float(r[8]) for r in rs]):.2f} |")

print("\n## A. 帶 output 的 prefill 單元是否擋住 decode（每格 r1/r2：decode 並行 p99 / max ms；unit＝單獨跑一個 prefill 單元的時間）")
print("| 組態 | decode B | 變體 | pu | unit ms | decode 單獨 p50 | 並行 p50 | p99 / max（r1；r2） | prompts（r1） |")
print("|--|--:|--|--:|--:|--:|--:|--|--:|")
for typ, ctx in (("b", 512), ("a", 2048)):
    for B in (8, 16, 32):
        for var in ("t0", "t16", "nolog"):
            R = reps(f"s2mbA_{typ}_{var}_B{B}_r*.txt")
            if not R: continue
            k0 = sorted(R)[0]
            for pu in sorted(R[k0][1]):
                cells = "；".join(f"{R[k][1][pu][6]} / {R[k][1][pu][7]}" for k in sorted(R) if pu in R[k][1])
                unit = R[k0][2].get(pu, (None,) * 5)[4]
                print(f"| ({typ}) ctx {ctx} | {B} | {var} | {pu} | {unit} | {R[k0][0][3]} | {R[k0][1][pu][4]} | {cells} | {R[k0][2].get(pu, ('',)*4)[3]} |")

print("\n## K. KV 取出（state_seq_get_data）")
print("| LP | MiB | decode B | rep | get 單獨 p50/max ms | set 單獨 p50 ms | get（decode 並行時）p50/p90/max ms | 並行時 decode p50/p99 ms |")
print("|--:|--:|--:|--|--|--:|--|--|")
for fn in sorted(glob.glob(os.path.join(d, "s2mbK_*.txt"))):
    for l in open(fn):
        m = KV.search(l)
        if m:
            g = m.groups()
            print(f"| {g[0]} | {g[1]} | {g[6]} | {re.search(r'_(r\d+)', fn).group(1)} | {g[3]}/{g[4]} | {g[5]} | {g[7]}/{g[8]}/{g[9]} | {g[10]}/{g[11]} |")

print("\n## R. PD_PARAMS_s2 第 1 節 sweep（tail 16；decode 並行 p99 ms r1/r2；>200 ms；prefill 並行 tok/s r1/r2）")
print("| 組態 | gate | pu | decode p99 r1/r2 | max r1/r2 | >200ms | prefill 並行 tok/s r1/r2 | prefill 單獨 |")
print("|--|--:|--:|--|--|--|--|--:|")
for cfg in ("a_B8", "b_B16", "b_B20"):
    for g in (0, 1):
        R = reps(f"s2mbR_{cfg}_g{g}_r*.txt")
        if not R: continue
        k0 = sorted(R)[0]
        for pu in sorted(R[k0][1]):
            rs = [R[k][1][pu] for k in sorted(R) if pu in R[k][1]]
            print(f"| {cfg} | {g} | {pu} | {'/'.join(r[6] for r in rs)} | {'/'.join(r[7] for r in rs)} | {'/'.join(r[10] for r in rs)} | "
                  f"{'/'.join(r[2] for r in rs)} | {rs[0][1]} |")
