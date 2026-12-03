"""yld_mp.py -- H200 L2/HBM memory-affinity partitions ("colors") as a PD isolation knob (2026-12-03).
Pre-registration: pd/MEASURE.md "記憶體分區（L2／HBM 親和分區）能不能取代共用頻寬".

Phase Q1 (recover the partition of every 4 KB chunk of a POOL_GB pool, no root):
  - SM A (smid YM_SMA, default 0) measures, for every chunk, the min over 3 DRAM-cold ld.global.cg latencies (cycles) of three
    different 128-B lines (yk_mp_lat, one claiming block on that SM, 32 warps x lane 0).
  - SM map: every SM probes its own 128 chunks (other lines); gap(s) = median latency on A-remote chunks - on A-local chunks
    (Otsu split of A's latencies) -> gap > 0: same side as A, gap < 0: other side. (Sign convention: same side sees the same
    chunks as near.)
  - SM B = the SM with the most negative gap (other side) measures every chunk again with a third set of lines.
  - color(chunk) = 0 if near to A's side, 1 if near to B's side; a chunk is "agreed" when A and B classify it oppositely
    (A near <=> B far). Tables below use agreed chunks only.
  - writes mp_q1.json (+ mp_lat.npz with raw latencies) BEFORE phase Q2/Q3.
Phase Q2/Q3 (per decode partition; partition P0 = 40 SM chosen as the 5 8-SM groups with the most SMs on side 0, P1 likewise
for side 1; prefill = the other 92 SM). Victims run on the decode green context (one call at a time, graph of K calls, %globaltimer
probes), loads on the prefill green context in 40 ms ON / 60 ms OFF bursts (fixed, as job 911704).
  victims: spin, clk (1-CTA FMA chain, in-kernel clock64/globaltimer -> SM MHz), a8x4 (yk_stream_u 8 blk/SM x U4 over a contiguous
           256 MB = anchor for 911704's s8x4), and yk_ctab 8 blk/SM x U4 over 64 Ki chunks (256 MB) taken from victim region:
           vI (contiguous chunks: interleaved colors), vX (random half of 128 Ki contiguous chunks: same sparsity as one color,
           both colors), vN (near color = the partition's side), vF (far color).
           If the partition is not pure (< 38 of 40 SM on its side), the same tables are also run with an SM mask (dynamic split,
           only the majority-side SMs work): vI_m, vN_m, vF_m.
  loads:   lo = (blocks/SM, U) whose interleaved alone GB/s on 92 SM is closest to YM_LO_GBS (1800); hi = 8 x 4.
           pI (1 GB contiguous chunks), pN (1 GB of the victim's near color), pF (1 GB of the far color), pFo (pF, but only on the
           prefill SMs of the far side: color AND SM side separated; dynamic split), and pstr (yk_stream_u, 1 GB contiguous,
           calibrated to ~1.8 TB/s, lo only: anchor for 911704's pstr).
usage: python yld_mp.py --out DIR     (env: YK_LIB, VP_GC_LIB, YM_POOL_GB, YM_SECS, YM_SECS_ALONE, YM_REPS, YM_BUDGET_S, YM_SMOKE)
"""
import argparse, ctypes, json, os, random, statistics, subprocess, sys, threading, time
import numpy as np, torch
from torch.cuda.streams import ExternalStream
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
T_START = time.time()
SMOKE = os.environ.get("YM_SMOKE", "0") == "1"
BUDGET = float(os.environ.get("YM_BUDGET_S", "120" if SMOKE else "600"))
POOL_GB = float(os.environ.get("YM_POOL_GB", "2" if SMOKE else "8"))
SECS = float(os.environ.get("YM_SECS", "0.15" if SMOKE else "1.0"))
SECS_ALONE = float(os.environ.get("YM_SECS_ALONE", "0.1" if SMOKE else "0.6"))
REPS = int(os.environ.get("YM_REPS", "1" if SMOKE else "2"))
dev = torch.device("cuda"); NSM = torch.cuda.get_device_properties(0).multi_processor_count
yk = ctypes.CDLL(os.environ["YK_LIB"])
gclib = ctypes.CDLL(os.environ.get("VP_GC_LIB", "vp_gc.so"))
def sp(s): return ctypes.c_void_p(s.cuda_stream)
def vp(t): return ctypes.c_void_p(t.data_ptr())
def nul(): return ctypes.c_void_p(0)
LOG = open(os.path.join(a.out, "ymp.jsonl"), "a")
def emit(d):
    print("arm " + json.dumps(d), flush=True); LOG.write(json.dumps(d) + "\n"); LOG.flush()
def el(): return f"{time.time() - T_START:.0f} s"
print(f"yld_mp: NSM {NSM}, pool {POOL_GB} GB, smoke {SMOKE}, secs {SECS}/{SECS_ALONE}, reps {REPS}, budget {BUDGET}", flush=True)

# ---------------- nvidia-smi sampler (whole run)
SMI = []
def sampler():
    p = subprocess.Popen(["nvidia-smi", "-i", os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0],
                          "--query-gpu=power.draw,clocks.sm,clocks_event_reasons.active", "--format=csv,noheader,nounits", "-lms", "100"],
                         stdout=subprocess.PIPE, text=True)
    for line in p.stdout: SMI.append((time.time(), line.strip()))
threading.Thread(target=sampler, daemon=True).start()
def smi_window(t0, t1):
    w = [r for (t, r) in SMI if t0 <= t <= t1 and r]
    pw, ck, rs = [], [], set()
    for r in w:
        try:
            x = [v.strip() for v in r.split(",")]; pw.append(float(x[0])); ck.append(float(x[1])); rs.add(x[2])
        except Exception: pass
    cap = any((int(v, 16) & 0x4) for v in rs if v.startswith("0x"))
    return dict(smi_MHz=statistics.median(ck) if ck else None, smi_MHz_min=min(ck) if ck else None,
                power_W=round(statistics.mean(pw), 1) if pw else None, power_max_W=max(pw) if pw else None,
                reasons="|".join(sorted(rs)), cap=cap, n_smi=len(w))

# ================= Q1: recover colors
CH = 4096
NCHK = int(POOL_GB * (1 << 30)) // CH
pool = torch.empty(NCHK * CH, dtype=torch.uint8, device=dev); pool.fill_(1); torch.cuda.synchronize()
PB = pool.data_ptr()
print(f"pool: {NCHK} chunks, base 0x{PB:x} (base % 2 MB = {PB % (1 << 21)})", flush=True)
S0 = torch.cuda.Stream()
def lines3(l0, l1, l2): return l0 | (l1 << 5) | (l2 << 10)
def lat_pass(tsm, chunks, per_sm, lines, warps=32):
    n = chunks.numel() if tsm >= 0 else per_sm
    out = torch.zeros(chunks.numel(), dtype=torch.int16, device=dev)
    for attempt in range(4):
        claim = torch.zeros(1024, dtype=torch.int32, device=dev)
        with torch.cuda.stream(S0):
            rc = yk.yk_mp_lat(sp(S0), 4 * NSM, warps, ctypes.c_void_p(PB), vp(chunks), n, per_sm, tsm, lines, 3, vp(out), vp(claim))
        torch.cuda.synchronize()
        cl = claim.cpu().numpy()
        if rc == 0 and (tsm < 0 or cl[tsm] == 1): return out.cpu().numpy().view(np.uint16).astype(np.int32), cl
        print(f"lat_pass tsm {tsm}: rc {rc}, claimed {int(cl.sum())}, retry", flush=True)
    raise RuntimeError("lat_pass: target SM never claimed")
def otsu(x):
    lo, hi = np.percentile(x, 0.5), np.percentile(x, 99.5)
    h, e = np.histogram(np.clip(x, lo, hi), bins=200, range=(lo, hi)); c = (e[:-1] + e[1:]) / 2
    w0 = np.cumsum(h); w1 = w0[-1] - w0; m0 = np.cumsum(h * c); mt = m0[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        between = w0 * w1 * ((m0 / w0) - ((mt - m0) / w1)) ** 2
    k = int(np.nanargmax(between)); return float(c[k])
def clusters(x, thr):
    lo, hi = x[x <= thr], x[x > thr]
    gap = float(np.median(hi) - np.median(lo)) if lo.size and hi.size else 0.0
    amb = float(np.mean(np.abs(x - thr) < 0.25 * gap)) if gap > 0 else 1.0
    h, e = np.histogram(x, bins=40, range=(np.percentile(x, 0.5), np.percentile(x, 99.5)))
    return dict(thr=thr, near_med=float(np.median(lo)) if lo.size else None, far_med=float(np.median(hi)) if hi.size else None,
                near_frac=float(lo.size / x.size), gap=gap, ambiguous_frac=amb,
                near_p5_p95=[float(np.percentile(lo, 5)), float(np.percentile(lo, 95))] if lo.size else None,
                far_p5_p95=[float(np.percentile(hi, 5)), float(np.percentile(hi, 95))] if hi.size else None,
                hist=[h.tolist(), [round(float(v), 1) for v in e]])
SMA = int(os.environ.get("YM_SMA", "0"))
allc = torch.arange(NCHK, dtype=torch.int32, device=dev)
t0 = time.time(); LA, claimA = lat_pass(SMA, allc, 0, lines3(0, 10, 20)); tA = time.time() - t0
thrA = otsu(LA); cA = clusters(LA, thrA)
print(f"Q1 SM A={SMA}: {tA:.2f} s; thr {thrA:.0f} cyc, near med {cA['near_med']}, far med {cA['far_med']}, near frac {cA['near_frac']:.3f}, "
      f"ambiguous {cA['ambiguous_frac']:.4f}", flush=True)
nearA = LA <= thrA
# SM map: SM s probes chunks [s*PER, (s+1)*PER) (other lines)
PER = 128
smc = torch.arange(1024 * PER, dtype=torch.int32, device=dev) % NCHK
LM, claimM = lat_pass(-1, smc, PER, lines3(3, 13, 23), warps=4)   # 4 warps/SM: ~530 loads in flight GPU-wide
smmap = {}
for s in np.nonzero(claimM)[0].tolist():
    lat = LM[s * PER:(s + 1) * PER]; ch = np.arange(s * PER, (s + 1) * PER) % NCHK; nA = nearA[ch]
    if nA.sum() < 8 or (~nA).sum() < 8: continue
    smmap[int(s)] = float(np.median(lat[~nA]) - np.median(lat[nA]))   # > 0: same side as A
sideA = sorted(s for s, g in smmap.items() if g > 0); sideB = sorted(s for s, g in smmap.items() if g <= 0)
print(f"Q1 SM map: {len(smmap)} SMs; side A {len(sideA)}, other side {len(sideB)}; gaps same-side med "
      f"{statistics.median([smmap[s] for s in sideA]) if sideA else None}, other med {statistics.median([smmap[s] for s in sideB]) if sideB else None}", flush=True)
if not sideB:
    json.dump(dict(stop="no SM on the other side", A=cA, smmap=smmap), open(os.path.join(a.out, "mp_q1.json"), "w"))
    print("STOP: no SM sees A's near chunks as far (pre-registered stop condition)", flush=True); sys.exit(5)
SMB = int(os.environ.get("YM_SMB", str(min(sideB, key=lambda s: smmap[s]))))
LB, claimB = lat_pass(SMB, allc, 0, lines3(6, 16, 26))
thrB = otsu(LB); cB = clusters(LB, thrB); nearB = LB <= thrB
agree = nearA != nearB
color = np.where(nearA, 0, 1).astype(np.int8)                    # 0 = near A's side, 1 = near B's side
cons = float(agree.mean())
print(f"Q1 SM B={SMB}: thr {thrB:.0f}, near med {cB['near_med']}, far med {cB['far_med']}; A/B consistent (opposite) {cons:.4f}", flush=True)
# 2 MB pages (by absolute address >> 21)
addr = PB + np.arange(NCHK, dtype=np.int64) * CH
pg = addr >> 21
pidx = (pg - pg[0]).astype(np.int64); npg_ = int(pidx[-1]) + 1
cnt = np.bincount(pidx, minlength=npg_); na = np.bincount(pidx, weights=agree.astype(np.float64), minlength=npg_)
c0 = np.bincount(pidx, weights=(agree & (color == 0)).astype(np.float64), minlength=npg_)
frac0 = (c0 / np.maximum(na, 1))[na >= 64]
# in-page pattern: color(off) == parity(off & m) ^ const(page), off = address bits 12..20; m from the first full page
off = ((addr >> 12) & 511).astype(np.int64)
full = np.nonzero(cnt == 512)[0]
mask_low = None; lin_ok = np.array([0.0])
if full.size:
    # brute-force the 9-bit mask on the first 16 full pages (job 961292 smoke: deriving it from single offsets of page 0 picked up
    # one misclassified chunk and gave a wrong mask)
    Ps = []
    for p in full[:16]:
        sp_ = pidx == p; Pp = np.zeros(512, np.int8); Pp[off[sp_]] = color[sp_]; Ps.append(Pp)
    Ps = np.array(Ps); o512 = np.arange(512)
    def fit(m):
        par_ = np.array([bin(o & m).count("1") & 1 for o in o512], np.int8); x = (Ps ^ par_).mean(axis=1)
        return float(np.maximum(x, 1 - x).mean())
    mask_low = max(range(512), key=fit)
    par = np.array([bin(o & mask_low).count("1") & 1 for o in range(512)], np.int8)
    pred = (par[off] ^ color).astype(np.float64)
    m1 = np.bincount(pidx, weights=pred * agree, minlength=npg_) / np.maximum(na, 1)
    lin_ok = np.maximum(m1, 1 - m1)[full]
pages = np.arange(npg_)
q1 = dict(pool_chunks=NCHK, base=PB, base_mod_2MB=PB % (1 << 21), SMA=SMA, SMB=SMB, t_passA_s=tA, A=cA, B=cB, consistent=cons,
          sm_side={str(s): (0 if s in sideA else 1) for s in smmap}, sm_gap={str(s): round(g, 1) for s, g in smmap.items()},
          n_side0=len(sideA), n_side1=len(sideB),
          pages=int(len(pages)), page_frac0_median=float(np.median(frac0)) if frac0.size else None,
          page_frac0_p1_p99=[float(np.percentile(frac0, 1)), float(np.percentile(frac0, 99))] if frac0.size else None,
          pages_within_0p45_0p55=float(np.mean((frac0 >= 0.45) & (frac0 <= 0.55))) if frac0.size else None,
          mask_low_bits12_20=mask_low, page_pattern_linear_match_median=float(np.median(lin_ok)),
          pages_pattern_linear_ge_0p99=float(np.mean(lin_ok >= 0.99)), color0_frac=float((color[agree] == 0).mean()))
json.dump(q1, open(os.path.join(a.out, "mp_q1.json"), "w"), indent=1)
np.savez_compressed(os.path.join(a.out, "mp_lat.npz"), LA=LA.astype(np.uint16), LB=LB.astype(np.uint16), LM=LM.astype(np.uint16), base=PB)
print("Q1 " + json.dumps({k: v for k, v in q1.items() if k not in ("A", "B", "sm_side", "sm_gap")}), flush=True)
print(f"Q1 side of A: {sideA}", flush=True); print(f"Q1 other side: {sideB}", flush=True)
if cons < 0.95 or cA["gap"] < 50:
    print("STOP: Q1 not clean (consistency < 0.95 or no bimodal gap) -> Q2/Q3 not run (pre-registered)", flush=True); sys.exit(5)
SIDE = {s: (0 if s in sideA else 1) for s in smmap}

# ================= tables (victim region = first quarter of the pool, load region = the rest)
NV = 65536 if not SMOKE else 16384      # victim: 256 MB (smoke 64 MB)
NL = 262144 if not SMOKE else 65536     # load: 1 GB (smoke 256 MB)
RV = NCHK // 4
idx = np.arange(NCHK)
def pick(lo, hi, col, n):
    m = agree[lo:hi] & (color[lo:hi] == col); c = idx[lo:hi][m][:n]
    if c.size < n: raise RuntimeError(f"not enough chunks of color {col} in [{lo},{hi}): {c.size} < {n}")
    return c
rng = np.random.default_rng(11)
TV = {"vI": idx[:NV], "vX": np.sort(rng.choice(2 * NV, NV, replace=False)), 0: pick(0, RV, 0, NV), 1: pick(0, RV, 1, NV)}
TL = {"pI": idx[RV:RV + NL], 0: pick(RV, NCHK, 0, NL), 1: pick(RV, NCHK, 1, NL)}
def dt(x): return torch.tensor(np.asarray(x, dtype=np.int32), device=dev)
TVd = {k: dt(v) for k, v in TV.items()}; TLd = {k: dt(v) for k, v in TL.items()}
print(f"tables: vX color0 frac {float((color[TV['vX']] == 0).mean()):.3f}, vI color0 frac {float((color[TV['vI']] == 0).mean()):.3f}", flush=True)
sink = torch.zeros(64, dtype=torch.int32, device=dev); fsink = torch.zeros(4096, dtype=torch.float32, device=dev)
ctrs = torch.zeros(4096, dtype=torch.int32, device=dev); CTRN = [0]
def new_ctr():
    CTRN[0] += 1; return ctrs[CTRN[0]:CTRN[0] + 1]

# ================= partitions from 8-SM groups
NG = None
grp_sms = {}
def gc_pair(ga, gb):
    A_ = (ctypes.c_int * len(ga))(*ga); B_ = (ctypes.c_int * len(gb))(*gb)
    out = (ctypes.c_ulonglong * 2)(); sms = (ctypes.c_int * 2)()
    rc = gclib.vp_gc_streams(A_, len(ga), B_, len(gb), out, sms)
    return rc, out, sms
def smids_of(stream_handle):
    s = ExternalStream(stream_ptr=stream_handle, device=dev); o = torch.full((4 * NSM,), -1, dtype=torch.int32, device=dev)
    yk.yk_smids(sp(s), 4 * NSM, vp(o)); torch.cuda.synchronize()
    return sorted(set(o.cpu().tolist()) - {-1})
for ng in (17, 16, 15):    # number of full groups (the id ng itself = remainder), as yld_lat.py
    rc, out, sms = gc_pair([0], [ng])
    if rc == 0: NG = ng; break
print(f"groups: {NG} full 8-SM groups + remainder (id {NG})", flush=True)
for gi in range(NG + 1):
    rc, out, sms = gc_pair([gi], [gi])
    if rc == 0: grp_sms[gi] = smids_of(out[0])
for gi, ss in grp_sms.items():
    print(f"group {gi}: {len(ss)} SM, side0 {sum(SIDE.get(s, -1) == 0 for s in ss)}, side1 {sum(SIDE.get(s, -1) == 1 for s in ss)}: {ss}", flush=True)
def choose(side):
    full_g = [g for g in range(NG)]
    return sorted(sorted(full_g, key=lambda g: -sum(SIDE.get(s, -1) == side for s in grp_sms.get(g, [])))[:5])

# ================= arms
MAXS = 40000
pb_d = torch.zeros(4 * MAXS + 8, dtype=torch.int64, device=dev); pb_p = torch.zeros(4 * 4096, dtype=torch.int64, device=dev)
cbuf = torch.zeros(2 * MAXS + 8, dtype=torch.int64, device=dev)
def probe(s, buf, i): yk.yk_probe(sp(s), vp(buf), i)
DUTY = [40.0, 60.0]
Q23 = []
def run_partition(pname, side):
    dg = choose(side); pgs = [g for g in range(NG + 1) if g not in dg]
    rc, out, sms = gc_pair(pgs, dg)
    if rc != 0:
        print(f"{pname}: green ctx failed rc {rc}; fallback to groups 0-4", flush=True)
        dg = [0, 1, 2, 3, 4]; pgs = [g for g in range(NG + 1) if g not in dg]; rc, out, sms = gc_pair(pgs, dg)
        if rc != 0: print(f"{pname}: fallback failed rc {rc}, skip", flush=True); return
    S_P = ExternalStream(stream_ptr=out[0], device=dev); S_D = ExternalStream(stream_ptr=out[1], device=dev)
    ND, NP = int(sms[1]), int(sms[0])
    dsm = smids_of(out[1]); psm = smids_of(out[0])
    dside = [SIDE.get(s, -1) for s in dsm]; n_on = sum(x == side for x in dside)
    psm_far = [s for s in psm if SIDE.get(s, -1) == 1 - side]
    pure = n_on >= ND - 2
    near, far = side, 1 - side
    info = dict(part=pname, side=side, groups_decode=dg, ND=ND, NP=NP, decode_smids=dsm, decode_on_side=n_on, pure=pure,
                prefill_on_far_side=len(psm_far), prefill_on_near_side=sum(SIDE.get(s, -1) == side for s in psm))
    print(f"{pname}: " + json.dumps(info), flush=True); emit(dict(kind="partition", **info))
    allow_d = torch.zeros(1024, dtype=torch.int32, device=dev); allow_d[[s for s in dsm if SIDE.get(s, -1) == side]] = 1
    allow_p = torch.zeros(1024, dtype=torch.int32, device=dev); allow_p[psm_far] = 1
    # ---- victims: name -> (fn(i), bytes)
    V = {}
    V["spin"] = (lambda i: yk.yk_spin(sp(S_D), ND, SPIN[0], vp(fsink)), None)
    V["a8x4"] = (lambda i: yk.yk_stream_u(sp(S_D), 4, ND * 8, vp(pool), ctypes.c_size_t(NV * CH), vp(sink)), NV * CH)
    vt = {"vI": TVd["vI"], "vX": TVd["vX"], "vN": TVd[near], "vF": TVd[far]}
    for k, t in vt.items():
        V[k] = (lambda i, t=t: yk.yk_ctab(sp(S_D), 4, ND * 8, vp(pool), vp(t), t.numel(), nul(), nul(), vp(sink)), NV * CH)
    if not pure:
        for k in ("vI", "vN", "vF"):
            t = vt[k]; c = new_ctr()
            def fm(i, t=t, c=c):
                c.zero_(); yk.yk_ctab(sp(S_D), 4, ND * 8, vp(pool), vp(t), t.numel(), vp(allow_d), vp(c), vp(sink))
            V[k + "_m"] = (fm, NV * CH)
    SPIN = [20000]
    with torch.cuda.stream(S_D):
        for _ in range(3): V["spin"][0](0)
        e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
        e0.record(S_D); V["spin"][0](0); e1.record(S_D); torch.cuda.synchronize()
        SPIN[0] = max(1000, int(SPIN[0] * 200.0 / (e0.elapsed_time(e1) * 1e3)))
    VK = {}; VG = {}
    for nm in list(V):
        fn, nb_ = V[nm]
        with torch.cuda.stream(S_D):
            for _ in range(2): fn(0)
            torch.cuda.synchronize()
            e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
            e0.record(S_D)
            for i in range(4): fn(i)
            e1.record(S_D); torch.cuda.synchronize(); tc = e0.elapsed_time(e1) / 4
            k = max(1, round(1.5 / tc)); gv = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gv, stream=S_D):
                for i in range(k): fn(i)
            torch.cuda.synchronize(); gv.replay(); torch.cuda.synchronize()
        VG[nm] = gv; VK[nm] = k
        extra = f", {nb_ / (tc * 1e-3) / 1e9:.0f} GB/s eager" if nb_ else ""
        print(f"{pname} victim {nm}: graph of {k} calls (eager {tc * 1e3:.1f} us{extra})", flush=True)
    CLK_IT = 200000
    # ---- loads
    def ctab_p(t, B, U, allow=None, c=None):
        if allow is None: return lambda: yk.yk_ctab(sp(S_P), U, NP * B, vp(pool), vp(t), t.numel(), nul(), nul(), vp(sink))
        def f():
            c.zero_(); yk.yk_ctab(sp(S_P), U, NP * B, vp(pool), vp(t), t.numel(), vp(allow), vp(c), vp(sink))
        return f
    def tcall(fn):
        with torch.cuda.stream(S_P):
            fn(); fn(); torch.cuda.synchronize()
            e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
            e0.record(S_P); fn(); fn(); fn(); e1.record(S_P); torch.cuda.synchronize()
        return e0.elapsed_time(e1) / 3
    cal = {bu: NL * CH / (tcall(ctab_p(TLd["pI"], *bu)) * 1e-3) / 1e9 for bu in ((1, 1), (2, 1), (4, 1), (1, 4), (2, 4))}
    tgt = float(os.environ.get("YM_LO_GBS", "1800")); LO = min(cal, key=lambda k: abs(cal[k] - tgt)); HI = (8, 4)
    print(f"{pname} load calibration (blocks/SM, U) -> pI GB/s alone: " + ", ".join(f"{k}:{v:.0f}" for k, v in cal.items()) + f"; lo {LO}, hi {HI}", flush=True)
    calS = {}
    for bu in ((1, 1), (2, 1), (4, 1), (1, 4)):
        calS[bu] = NL * CH / (tcall(lambda bu=bu: yk.yk_stream_u(sp(S_P), bu[1], NP * bu[0], ctypes.c_void_p(PB + RV * CH), ctypes.c_size_t(NL * CH), vp(sink))) * 1e-3) / 1e9
    PS = min(calS, key=lambda k: abs(calS[k] - 1800))
    L = {}
    for lv, (B, U) in (("lo", LO), ("hi", HI)):
        L[f"{lv}_pI"] = ctab_p(TLd["pI"], B, U); L[f"{lv}_pN"] = ctab_p(TLd[near], B, U); L[f"{lv}_pF"] = ctab_p(TLd[far], B, U)
        L[f"{lv}_pFo"] = ctab_p(TLd[far], B, U, allow_p, new_ctr())
    L["lo_pstr"] = lambda: yk.yk_stream_u(sp(S_P), PS[1], NP * PS[0], ctypes.c_void_p(PB + RV * CH), ctypes.c_size_t(NL * CH), vp(sink))
    GRAPH, GMS, PCALL = {}, {}, {}
    for name, fn in L.items():
        tc = tcall(fn); k = max(1, round(8.0 / tc))
        with torch.cuda.stream(S_P):
            gph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gph, stream=S_P):
                for _ in range(k): fn()
            torch.cuda.synchronize(); gph.replay(); gph.replay(); torch.cuda.synchronize()
            e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
            e0.record(S_P)
            for _ in range(3): gph.replay()
            e1.record(S_P); torch.cuda.synchronize()
        GRAPH[name] = gph; GMS[name] = e0.elapsed_time(e1) / 3; PCALL[name] = (k, tc)
        print(f"{pname} load {name}: call {tc * 1e3:.0f} us ({NL * CH / (tc * 1e-3) / 1e9:.0f} GB/s alone), graph of {k} = {GMS[name]:.2f} ms", flush=True)
    emit(dict(kind="loadcal", part=pname, lo=list(LO), hi=list(HI), cal={str(k): round(v) for k, v in cal.items()},
              pstr=list(PS), cal_pstr={str(k): round(v) for k, v in calS.items()},
              alone_GBs={n: round(NL * CH / (PCALL[n][1] * 1e-3) / 1e9) for n in L}))

    def arm(vname, lname, secs, rep):
        isclk = vname == "clk"
        fn = None if vname == "none" else ((lambda i: yk.yk_clk(sp(S_D), CLK_IT, vp(cbuf), i)) if isclk else (lambda i: VG[vname].replay()))
        R = max(1, round(DUTY[0] / GMS[lname])) if lname != "none" else 0
        samples, rev = [], []
        last = None; bev = None; off_until = 0.0; nb = 0
        torch.cuda.synchronize(); t0 = time.time(); t_end = t0 + secs
        while True:
            now = time.time()
            if lname != "none":
                if bev is None and now >= off_until and now < t_end and 2 * nb + 2 <= pb_p.numel() // 2:
                    with torch.cuda.stream(S_P):
                        probe(S_P, pb_p, 2 * nb); e0 = torch.cuda.Event(enable_timing=True); e0.record(S_P)
                        for _ in range(R): GRAPH[lname].replay()
                        e1 = torch.cuda.Event(enable_timing=True); e1.record(S_P); probe(S_P, pb_p, 2 * nb + 1)
                    rev.append((e0, e1)); bev = e1; nb += 1
                elif bev is not None and bev.query():
                    bev = None; off_until = time.time() + DUTY[1] / 1000.0
            if fn is not None and now < t_end and len(samples) < MAXS and (last is None or last.query()):
                i = len(samples)
                with torch.cuda.stream(S_D):
                    probe(S_D, pb_d, 2 * i); torch.cuda._sleep(40000)
                    e0 = torch.cuda.Event(enable_timing=True); e0.record(S_D)
                    fn(i)
                    e1 = torch.cuda.Event(enable_timing=True); e1.record(S_D); probe(S_D, pb_d, 2 * i + 1)
                samples.append((e0, e1)); last = e1
            elif now >= t_end and bev is None:
                break
            elif fn is None:
                time.sleep(0.0002)
        torch.cuda.synchronize(); t1 = time.time()
        r = dict(kind="arm", part=pname, victim=vname, load=lname, rep=rep, duty=list(DUTY), secs=round(t1 - t0, 2))
        r.update(smi_window(t0 + 0.05, t1))
        B = []
        if lname != "none":
            P = pb_p[:4 * nb].view(-1, 2)[:, 0].cpu().tolist(); B = [(P[2 * b], P[2 * b + 1]) for b in range(nb)]
            bms = [x.elapsed_time(y) for x, y in rev]; pc = statistics.median(bms) / (R * PCALL[lname][0])
            r.update(n_burst=nb, burst_ms=round(statistics.median(bms), 2), pre_call_us=round(pc * 1e3, 1), R=R,
                     load_GBs_in_arm=round(NL * CH / (pc * 1e-3) / 1e9))
        if fn is not None:
            n = len(samples); Pd = pb_d[:4 * n].view(-1, 2)[:, 0].cpu().tolist()
            us = [x.elapsed_time(y) * 1e3 / VK.get(vname, 1) for x, y in samples]
            cyc = None
            if isclk:
                cb = cbuf[:2 * n].view(-1, 2).cpu().tolist(); us = [c[0] / 1e3 for c in cb]; cyc = [c[1] for c in cb]
            on, off = [], []
            for i in range(n):
                s0, s1 = Pd[2 * i], Pd[2 * i + 1]
                if any(bs <= s0 and s1 <= be for bs, be in B): on.append(i)
                elif all(s1 < bs or s0 > be for bs, be in B): off.append(i)
            def med(ix, arr=us): return statistics.median(arr[j] for j in ix) if ix else None
            allix = list(range(n))
            r.update(K=VK.get(vname, 1), n=n, n_on=len(on), n_off=len(off), us_all=med(allix), us_on=med(on), us_off=med(off))
            if isclk:
                r.update(MHz_all=med(allix, cyc) / med(allix) if n else None, MHz_on=(med(on, cyc) / med(on)) if on else None)   # cycles / us = MHz
            nb_ = V.get(vname, (None, None))[1]
            if nb_:
                r.update(GBs_on=nb_ / med(on) / 1e3 if on else None, GBs_off=nb_ / med(off) / 1e3 if off else None, GBs_all=nb_ / med(allix) / 1e3)
        return r
    vict = list(V) + ["clk"]
    under = ["spin", "clk", "vI", "vN", "vF"] + [v for v in V if v.endswith("_m")]
    for rep in range(REPS):
        print(f"== {pname} rep {rep} {time.strftime('%T')} ({el()})", flush=True)
        cells = [(v, "none") for v in vict] + [(v, l) for v in under for l in L] + [("a8x4", "lo_pstr"), ("a8x4", "lo_pI")] + [("none", l) for l in L]
        random.Random(rep * 101 + side).shuffle(cells)
        for v, l in cells:
            if time.time() - T_START > BUDGET: Q23.append(("skip", pname, v, l)); continue
            try:
                emit(arm(v, l, SECS_ALONE if l == "none" else SECS, rep))
            except Exception as ex:
                print(f"arm {pname} {v}|{l} FAILED {ex!r}", flush=True)

run_partition("P0", 0)
if not SMOKE: run_partition("P1", 1)
print(f"ymp done {el()}, skipped {len(Q23)} arms (budget {BUDGET:.0f} s)", flush=True)
