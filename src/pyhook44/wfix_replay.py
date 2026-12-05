"""Offline replay of the weight (A) fix on a serving run's controller logs (12-05; pd/MEASURE.md "G3 權重 (A) 修正"). 0 SU.
usage: wfix_replay.py <arm.bwa.jsonl[.gz]> <arm.steplog.jsonl[.gz]> <bench_dir> <arm> <ctrl_dir (src/pd)> [diag.txt deltas]
Inputs per window, all from the logs of the run:
  T_v, T_l       : the logged busy-time T (the controller's input).
  ITL proxy      : mean decode step GPU ms in the window (steplog), the de-quantised stand-in for the online ITL / TPOT.
  TTFT           : requests are matched to windows by cumulative prefill tokens (bwa 'np', tokens / layer summed over
                   layers = prompt tokens) against the bench JSONs in run order (warm, solo, r1 ... r15; all prompts ~2047
                   tokens, FIFO); the window's raw w_l is the mean TTFT of the requests whose prefill completed in it.
                   Online the hook would read the same quantity from the request objects (arrival -> first token).
Weights:
  old   : as logged (w_v = window / (steps x SLO) -- quantised; w_l = prefill call time / SLO -- no queueing).
  new   : raw_v = ITL proxy / TPOT SLO, raw_l = TTFT / TTFT SLO; EMA updated ONLY in clean contention windows at the origin
          rung (this and the previous window contended, controller at origin and not probing), so a probe cannot move them.
          EMA constant from noise: per side, alpha such that the EMA's weight noise moves J by at most a third of what the T
          noise does (the 3 of the 3-sigma margin): sqrt(alpha/(2-alpha)) * sd_w * mean_T <= mean_w * sd_T / 3, with sd from
          adjacent differences / sqrt(2) over the first 200 clean windows (warm-up; causal).
  dens  : weights from the attainment metric itself (see MEASURE): w_side = share of passing requests within 20% below that
          side's SLO per unit ln-latency, / mean T. Here the TPOT of a request is its final bench TPOT (not causal; proxy).
Controllers: ES8 (as served) and ES9 (bwa_ctrl6: J differences at one weight vector). Rung-dependent T for counterfactual
windows: T(rung) = T_logged - D(logged rung) + D(rung), D = probe windows minus the 4 pmoe windows before AND the 4 after
(the lag window skipped): part (+0.037, -0.070) without the 17 s probe (a load-regime shift: the windows after it, back at pmoe,
show the same T), pm85 (+0.033, -0.079); rungs never probed long enough (pm70 and beyond) reuse pm85 (assumption).
Reports: J noise (sd of adjacent-window J difference / sqrt 2, origin contended windows), probes, what blocked probe starts,
rung dwell, budget, and sum(J_ctrl - J_at_origin) at the dens weights (a proxy for the attainment-relevant objective).
"""
import bisect
import collections
import gzip
import json
import math
import statistics as S
import sys

bwa, slog, bdir, arm, cdir = sys.argv[1:6]
sys.path.insert(0, cdir)
from bwa_ctrl import VERSIONS   # noqa: E402
from bwa_ctrl5 import ES8       # noqa: E402
from bwa_ctrl6 import ES9       # noqa: E402

LADDER = ["part", "pmoe", "pm85", "pm70", "pm55", "pm40", "pm@40"]; ORIGIN = 1
SLO_V, SLO_L = 27.1, 281.0
D = {"pmoe": (0.0, 0.0), "part": (0.037, -0.070), "pm85": (0.033, -0.079)}   # probe vs 4 pmoe windows before + 4 after; part without the 17 s regime-shift probe
for r in ("pm70", "pm55", "pm40", "pm@40"):
    D[r] = D["pm85"]


def rd(p):
    return [json.loads(ln) for ln in (gzip.open(p, "rt") if p.endswith(".gz") else open(p))]


W = rd(bwa); SL = {round(r["t"], 6): r for r in rd(slog)}
# ---- request TTFT / TPOT by cumulative prompt tokens
reqs = []
for seg in ("warm", "solo", "r1", "r2.5", "r5", "r8", "r11", "r12", "r13", "r14", "r15"):
    d = json.load(open(f"{bdir}/{arm}.{seg}.json"))
    for n, t, it in zip(d["input_lens"], d["ttfts"], d["itls"]):
        reqs.append((n, t * 1e3, (S.mean(it) * 1e3) if it else None))
cum = []; c = 0
for n, _, _ in reqs:
    c += n; cum.append(c)
done = 0; cnp = 0.0
win_ttft = []; win_tpot = []
for w in W:
    cnp += w["np"]; j = bisect.bisect_right(cum, cnp)
    win_ttft.append([reqs[k][1] for k in range(done, min(j, len(reqs)))])
    win_tpot.append([reqs[k][2] for k in range(done, min(j, len(reqs))) if reqs[k][2] is not None])
    done = max(done, min(j, len(reqs)))
print(f"requests matched {done}/{len(reqs)} (prompt tokens in log {cnp:.0f}, in bench {cum[-1]})")


def itl(w):
    r = SL.get(round(w["t"], 6)); d = r["d"] if r else []
    return S.mean(x for _, x in d) if d else None


obs = [k for k, w in enumerate(W) if w["tv"] is not None and w["tl"] is not None]


def clean(k):
    return W[k]["cont"] and k > 0 and W[k - 1]["cont"]


# ---- EMA constants from the noise of the first 200 clean origin windows
def ema_alpha(rawk, Tkey):
    xs = [(rawk(k), W[k][Tkey]) for k in obs if clean(k) and W[k]["rung"] == "pmoe" and rawk(k) is not None][:200]
    w_ = [a for a, _ in xs]; T_ = [b for _, b in xs]
    sdw = S.pstdev([b - a for a, b in zip(w_, w_[1:])]) / math.sqrt(2); sdT = S.pstdev([b - a for a, b in zip(T_, T_[1:])]) / math.sqrt(2)
    r = S.mean(w_) * sdT / (3 * S.mean(T_) * sdw); a = min(1.0, 2 * r * r / (1 + r * r))
    return a, dict(n=len(xs), mean_w=round(S.mean(w_), 3), sd_w=round(sdw, 3), mean_T=round(S.mean(T_), 3), sd_T=round(sdT, 3), alpha=round(a, 4), tau_windows=round(1 / a, 1))


raw_v = lambda k: (itl(W[k]) / SLO_V) if itl(W[k]) is not None else None
raw_l = lambda k: (S.mean(win_ttft[k]) / SLO_L) if win_ttft[k] else None
av, iv = ema_alpha(raw_v, "tv"); al, il = ema_alpha(raw_l, "tl")
print(f"EMA from noise: w_v {iv}; w_l {il}")

# dens weights (attainment sensitivity), from all requests of the 1000-request segments (proxy; constant)
h = 0.2; tail = [(r[1], r[2]) for r in reqs[-5000:] if r[2] is not None]
SLOL_req, SLOV_req = 7.5 * 36.0, 7.5 * 3.60   # SCOREBOARD v1 thresholds of this job (ref g0 solo: TTFT 36 ms, TPOT 3.60 ms)
nv = sum(1 for t, v in tail if t <= SLOL_req and SLOV_req / (1 + h) < v <= SLOV_req) / len(tail) / math.log(1 + h)
nl = sum(1 for t, v in tail if v <= SLOV_req and SLOL_req / (1 + h) < t <= SLOL_req) / len(tail) / math.log(1 + h)
Tm = (S.mean(W[k]["tv"] for k in obs), S.mean(W[k]["tl"] for k in obs))
w_dens = (nv / Tm[0], nl / Tm[1])
print(f"dens weights (r11..r15 requests): boundary density v {nv:.3f}, l {nl:.3f} -> w {tuple(round(x, 3) for x in w_dens)}")


def run(mode, cls):
    vfin = dict(VERSIONS["v5.1"]); vfin.update(jump=1.2, seq=True, hk=6.0)
    class C(cls):
        def _changed(self, w): return self.lastw is None
    c = C(len(LADDER), origin=ORIGIN, sig=0.02, eps=0.0005, wtol=0.0, jlow=True, abort="B0", **vfin)
    c.setting((1.0, 1.0))
    ev = [None, None]; why = collections.Counter(); dwell = collections.Counter(); Bt = []; Js = []; gain = 0.0; prevcur = ORIGIN
    for k in obs:
        x = W[k]; rung = LADDER[c.cur]
        dl = D[x["rung"]]; dn = D[rung]
        tv = x["tv"] - dl[0] + dn[0]; tl = x["tl"] - dl[1] + dn[1]
        if mode == "old":
            w = tuple(x["w"])
        elif mode == "dens":
            w = w_dens
        else:
            if clean(k) and c.cur == ORIGIN and prevcur == ORIGIN and c.cand is None:
                for i, (rv, a) in enumerate(((raw_v(k), av), (raw_l(k), al))):
                    if rv is not None:
                        ev[i] = rv if ev[i] is None else (1 - a) * ev[i] + a * rv
            w = (ev[0] if ev[0] is not None else 1.0, ev[1] if ev[1] is not None else 1.0)
        if c.cur == ORIGIN:
            Js.append(w[0] * tv + w[1] * tl)
        gain += w_dens[0] * (tv - (x["tv"] - dl[0])) + w_dens[1] * (tl - (x["tl"] - dl[1]))
        pre = c.cand; prevcur = c.cur; pre_wait = c.wait
        c.observe(w, tv, tl)
        if pre is None and c.cand is None and len(c.acc_cur) >= c.P:
            if pre_wait > 0:
                why["wait"] += 1
            elif c.gate and c.i == c.o and w[0] * c.beta_d < w[1] / 2:
                why["gate"] += 1
            elif c.ni < c.NI0:
                why["warmup"] += 1
            elif c.B < 0:
                why["budget"] += 1
            else:
                why["lossmem/other"] += 1
        if pre is None and c.cand is not None:
            why["started"] += 1
        Bt.append(c.B); dwell[rung] += 1
        c.setting(w)
    noise = S.pstdev([b - a for a, b in zip(Js, Js[1:])]) / math.sqrt(2)
    tot = sum(dwell.values())
    return dict(J_noise_sd=round(noise, 4), J_mean_origin=round(S.mean(Js), 3), probes=c.probes, blocked=dict(why),
                B_min=round(min(Bt), 4), B_neg_pct=round(100 * sum(1 for b in Bt if b < 0) / len(Bt), 1),
                dwell_pct={r: round(100 * v / tot, 2) for r, v in dwell.items()}, dens_gain_vs_origin=round(gain, 3))


for name, mode, cls in (("old w + ES8 (as served)", "old", ES8), ("old w + ES9", "old", ES9), ("new w + ES8", "new", ES8),
                        ("new w + ES9", "new", ES9), ("dens w + ES9", "dens", ES9)):
    print(f"{name}: {run(mode, cls)}")
