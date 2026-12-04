"""yld_side.py -- per-node L2-side check (pd/MEASURE.md "逐節點側別驗證", 2026-12-05). Import and call side_check() at the start of
any job that uses part of the SMs (green contexts, SM masks); or run standalone: python yld_side.py --out DIR  (YS_LIB = yld_side_k.so).
Method = the 記憶體分區 Q1 SM-side step, shortened (~0.1 s):
  1. SM A (smid 0) measures DRAM-cold load latency (min of 3 lines) on N = NSM x 64 random 4 KB chunks of a 512 MB pool; Otsu threshold
     on its bimodal histogram -> near / far chunks; gap_A = median far - median near (cycles).
  2. Every SM s measures its own 64 of those chunks with 3 other lines; gap_s = median over A-far chunks - median over A-near chunks.
     gap_s > 0 -> same side as A; < 0 -> the other side. |gap_s| < 0.25 gap_A -> ambiguous.
  3. Compare with the table used by yld_g2b.py (side of A = side 0 of the table: groups 0,4,5,6,11,12,13 + smids 120,121,124-131).
Pass (pre-registered): gap_A >= 50 cycles, ambiguous SMs <= 2, agreement with the table >= 130 / 132 SMs (either labelling).
Returns dict(ok, gap_A, n_amb, agree, side={smid: 0/1}, ms). No set -e / sys.exit inside: the caller decides what to do on failure.
"""
import ctypes, os, statistics as st, time
import torch
def _grp(g):
    if g < 8: b = 2 * g; return {b, b + 1, b + 16, b + 17, b + 32, b + 33, b + 48, b + 49}
    if g < 15: b = 64 + 2 * (g - 8); return {b, b + 1, b + 14, b + 15, b + 28, b + 29, b + 42, b + 43}
    return set(range(120, 132))
TABLE_SIDE0 = set().union(*[_grp(g) for g in (0, 4, 5, 6, 11, 12, 13)]) | {120, 121} | set(range(124, 132))
def _otsu(xs):
    xs = sorted(xs); best = (-1, xs[len(xs) // 2])
    for t in range(min(xs), max(xs) + 1, 2):
        a = [x for x in xs if x <= t]; b = [x for x in xs if x > t]
        if len(a) < 5 or len(b) < 5: continue
        v = len(a) * len(b) * (st.mean(b) - st.mean(a)) ** 2
        if v > best[0]: best = (v, t)
    return best[1]
def side_check(dev="cuda", lib=None, nsm=None, per_sm=64, pool_mb=512, seed=1):
    t0 = time.time(); ys = ctypes.CDLL(lib or os.environ["YS_LIB"])
    nsm = nsm or torch.cuda.get_device_properties(dev).multi_processor_count
    pool = torch.empty(pool_mb << 20, dtype=torch.uint8, device=dev); pool.fill_(1)
    flush = torch.empty(256 << 20, dtype=torch.uint8, device=dev); flush.fill_(2)          # evict the pool from L2 (50 MB)
    nch = (pool_mb << 20) // 4096; N = nsm * per_sm
    g = torch.Generator(device="cpu"); g.manual_seed(seed)
    chunks = torch.randperm(nch, generator=g)[:N].to(torch.int32).to(dev)
    s = torch.cuda.current_stream(dev); sp = ctypes.c_void_p(s.cuda_stream)
    vp = lambda t: ctypes.c_void_p(t.data_ptr())
    outA = torch.zeros(N, dtype=torch.int16, device=dev); claim = torch.zeros(1024, dtype=torch.int32, device=dev)
    rc1 = ys.ys_lat(sp, 4 * nsm, 32, vp(pool), vp(chunks), N, per_sm, 0, 0 | (1 << 5) | (2 << 10), 3, vp(outA), vp(claim))
    torch.cuda.synchronize(); latA = (outA.to(torch.int32) & 0xFFFF).cpu().tolist()
    flush.fill_(3); claim.zero_(); outS = torch.zeros(N, dtype=torch.int16, device=dev)
    rc2 = ys.ys_lat(sp, 4 * nsm, 32, vp(pool), vp(chunks), N, per_sm, -1, 3 | (4 << 5) | (5 << 10), 3, vp(outS), vp(claim))
    torch.cuda.synchronize(); latS = (outS.to(torch.int32) & 0xFFFF).cpu().tolist()
    thr = _otsu(latA); near = [x for x in latA if x <= thr]; far = [x for x in latA if x > thr]
    gapA = (st.median(far) - st.median(near)) if near and far else 0
    side = {}; gaps = {}; amb = []
    for sm in range(nsm):
        idx = range(sm * per_sm, (sm + 1) * per_sm)
        f = [latS[i] for i in idx if latA[i] > thr and latS[i] > 0]; n_ = [latS[i] for i in idx if latA[i] <= thr and latS[i] > 0]
        if len(f) < 5 or len(n_) < 5: amb.append(sm); continue
        gp = st.median(f) - st.median(n_); gaps[sm] = gp; side[sm] = 0 if gp > 0 else 1
        if abs(gp) < 0.25 * gapA: amb.append(sm)
    tab = {sm: (0 if sm in TABLE_SIDE0 else 1) for sm in range(nsm)}
    a0 = sum(1 for sm in side if side[sm] == tab[sm]); a1 = sum(1 for sm in side if side[sm] != tab[sm])
    agree = max(a0, a1)
    ok = rc1 == 0 and rc2 == 0 and gapA >= 50 and len(amb) <= 2 and agree >= nsm - 2
    del pool, flush; torch.cuda.synchronize()
    return dict(ok=ok, rc=(rc1, rc2), thr=thr, gap_A=gapA, near_med=st.median(near) if near else None, far_med=st.median(far) if far else None,
                n_amb=len(amb), amb=amb, agree=agree, n_side0=sum(1 for v in side.values() if v == 0), side=side,
                gaps={k: round(v) for k, v in gaps.items()}, mismatch=[sm for sm in side if (side[sm] == tab[sm]) != (a0 >= a1)], ms=round((time.time() - t0) * 1e3))
if __name__ == "__main__":
    import argparse, json
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    r = side_check()
    print(json.dumps({k: v for k, v in r.items() if k not in ("side", "gaps")}))
    with open(os.path.join(a.out, "side.json"), "w") as f: json.dump(r, f)
