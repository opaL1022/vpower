# x4_an.py -- summarize x4 ncu CSV (decode kernels on green contexts): per labelled group, per kernel
import csv, re, sys, collections
rows = list(csv.reader(open(sys.argv[1])))
hi = next(i for i, r in enumerate(rows) if "Kernel Name" in r); H = rows[hi]; D = [r for r in rows[hi + 2:] if len(r) == len(H)]
ix = {h: i for i, h in enumerate(H)}; nv = next(i for i, h in enumerate(H) if h.startswith("thread Domain"))
def f(r, k):
    try: return float(r[ix[k]].replace(",", ""))
    except Exception: return float("nan")
def short(n):
    n = re.sub(r"^void ", "", n)
    for t in ("fused_moe_kernel", "FlashAttnFwdCombine", "FlashAttnFwdSm90", "moe_align", "count_and_sort", "act_and_mul", "moe_sum", "per_token_group_quant", "prepare_varlen"):
        if t in n: return t
    return re.sub(r"[<(].*", "", n)[:30]
print("| group | kernel | grid | block | waves/SM | time us | achieved occ % | DRAM % peak | DRAM MB | L2 % | L1tex % | LSB stall | occ limit reg/smem |")
print("|--|--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--|")
for r in D:
    lab = re.findall(r"<default domain>:([a-z0-9]+\|\d+):", r[nv]); lab = lab[0] if lab else "?"
    print(f"| {lab} | {short(r[ix['Kernel Name']])} | {r[ix['launch__grid_size']]} | {r[ix['launch__block_size']]} | {r[ix['launch__waves_per_multiprocessor']]} | "
          f"{f(r,'gpu__time_duration.sum')/1e3:.1f} | {f(r,'sm__warps_active.avg.pct_of_peak_sustained_active'):.1f} | {f(r,'dram__throughput.avg.pct_of_peak_sustained_elapsed'):.1f} | "
          f"{f(r,'dram__bytes_read.sum')/1e6:.2f} | {f(r,'lts__throughput.avg.pct_of_peak_sustained_elapsed'):.1f} | {f(r,'l1tex__throughput.avg.pct_of_peak_sustained_active'):.1f} | "
          f"{f(r,'smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio'):.1f} | {r[ix['launch__occupancy_limit_registers']]}/{r[ix['launch__occupancy_limit_shared_mem']]} |")
