"""kernel_cmp.py -- per-kernel prefill slowdown under concurrency, from nsys sqlite exports (CUPTI kernel activity,
not serialized). usage: python3 kernel_cmp.py <solo.sqlite> <load.sqlite> [<decode-alone.sqlite>]
Prefill kernels = kernels with grid >= 1000 CTAs on the prefill stream (the stream carrying the largest-grid
fused_moe kernel); every other stream counts as decode (fused_moe / act_and_mul / FA3 'device_kernel' with the prefill grid). For each such
(name, grid, block): median duration in the solo window (prefill alone) and in the load window split by how much of
the kernel's own span overlapped decode-stream kernels (0 %, 1-50 %, 50-90 %, >= 90 %). Decode kernels: median
duration in the decode-alone window vs the load window when overlapping a prefill kernel (>= 90 %) or not (0 %)."""
import sqlite3, sys, statistics as st, collections, bisect

def load(f):
    c = sqlite3.connect(f)
    names = dict(c.execute("select id, value from StringIds"))
    K = [(s, e, sid, names.get(sn, str(sn))[:40], g, b) for s, e, sid, sn, g, b in
         c.execute("select start, end, streamId, shortName, gridX*gridY*gridZ, blockX*blockY*blockZ from CUPTI_ACTIVITY_KIND_KERNEL")]
    busy = collections.Counter()
    for s, e, sid, *_ in K:
        busy[sid] += e - s
    return K, busy

def union(iv):
    iv = sorted(iv); out = []
    for s, e in iv:
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out

def ov_frac(s, e, U, starts):
    i = max(0, bisect.bisect_right(starts, s) - 1); tot = 0
    while i < len(U) and U[i][0] < e:
        tot += max(0, min(e, U[i][1]) - max(s, U[i][0])); i += 1
    return tot / (e - s) if e > s else 0

def pstream(K):
    """prefill stream = the stream carrying the largest-grid fused_moe kernel (prefill M ~ 2k tokens)"""
    m = max(((g, sid) for s, e, sid, n, g, b in K if n.startswith("fused_moe")), default=(0, None))
    return m[1]
solo, sb = load(sys.argv[1]); lo, lb = load(sys.argv[2])
pre_l, pre_s = pstream(lo), pstream(solo)
pre_keys = {(n, g, b) for s, e, sid, n, g, b in lo if sid == pre_l and g >= 1000}
Ud = union([(s, e) for s, e, sid, *_ in lo if sid != pre_l]); Uds = [u[0] for u in Ud]
Up = union([(s, e) for s, e, sid, n, g, b in lo if sid == pre_l]); Ups = [u[0] for u in Up]
dec_l = None
print(f"prefill stream: solo {pre_s}, load {pre_l}; decode = every other stream")
print("| prefill kernel | grid | solo n / p50 us | load: overlap 0% | 1-50% | 50-90% | >=90% | stretch (>=90% / solo) |")
print("|--|--:|--|--|--|--|--|--:|")
for key in sorted(pre_keys, key=lambda k: -sum(e - s for s, e, sid, n, g, b in lo if (n, g, b) == k))[:10]:
    sd = [(e - s) / 1e3 for s, e, sid, n, g, b in solo if (n, g, b) == key and sid == pre_s]
    bins = collections.defaultdict(list)
    for s, e, sid, n, g, b in lo:
        if (n, g, b) != key or sid != pre_l:
            continue
        f = ov_frac(s, e, Ud, Uds)
        bins[0 if f == 0 else 1 if f < .5 else 2 if f < .9 else 3].append((e - s) / 1e3)
    cell = lambda v: f"{len(v)} / {st.median(v):.1f}" if v else "—"
    st_ = (st.median(bins[3]) / st.median(sd)) if bins[3] and sd else float("nan")
    print(f"| {key[0]} | {key[1]} | {cell(sd)} | {cell(bins[0])} | {cell(bins[1])} | {cell(bins[2])} | {cell(bins[3])} | x{st_:.2f} |")
if len(sys.argv) > 3:
    da, dab = load(sys.argv[3]); pre_a = pstream(da)
    print("\n| decode kernel | grid | decode-alone n / p50 us | load, no prefill overlap | load, >=90% prefill overlap | stretch |")
    print("|--|--:|--|--|--|--:|")
    top = collections.Counter()
    for s, e, sid, n, g, b in lo:
        if sid != pre_l:
            top[(n, g, b)] += e - s
    for key, _ in top.most_common(8):
        a_ = [(e - s) / 1e3 for s, e, sid, n, g, b in da if sid != pre_a and (n, g, b) == key]
        z, h = [], []
        for s, e, sid, n, g, b in lo:
            if sid == pre_l or (n, g, b) != key:
                continue
            f = ov_frac(s, e, Up, Ups)
            (z if f == 0 else h if f >= .9 else []).append((e - s) / 1e3)
        cell = lambda v: f"{len(v)} / {st.median(v):.1f}" if v else "—"
        r = st.median(h) / st.median(z) if h and z else float("nan")
        print(f"| {key[0]} | {key[1]} | {cell(a_)} | {cell(z)} | {cell(h)} | x{r:.2f} |")
