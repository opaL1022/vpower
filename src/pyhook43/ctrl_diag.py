"""Exact offline replay of the serving controller from its own bwa.jsonl, with the reason for every decision (12-05, (a) 972208).
usage: ctrl_diag.py <arm.bwa.jsonl[.gz]> <ctrl_dir (src/pd)> [ladder csv] [origin rung]
The server calls ctrl.observe(w, tv, tl) then ctrl.setting(w) exactly on the windows whose logged tv and tl are both set, with
the logged w; the controller is deterministic, so feeding the same sequence reproduces it (checked: rung per window must equal
the logged rung of the NEXT window). ES8D = ES8n with the probe-start checks of ES8.observe copied in order to count, at every
point where a probe could start (cand None, >= P windows at the current rung), which check stopped it:
  wait (backoff) / gate (w_v*beta < w_l/2) / warmup (ni < NI0) / budget (B < 0) / lossmem / started.
Each probe: rung, windows, end (abort = B < 0 inside the probe; sprt+ / sprt- / pmax), mean J of the probe vs the reference
windows (acc_cur), and the paired T_v / T_l change.
"""
import collections
import gzip
import json
import statistics as S
import sys

bwa, cdir = sys.argv[1:3]
LADDER = sys.argv[3].split(",") if len(sys.argv) > 3 else ["part", "pmoe", "pm85", "pm70", "pm55", "pm40", "pm@40"]
ORIGIN = LADDER.index(sys.argv[4]) if len(sys.argv) > 4 else 1
sys.path.insert(0, cdir)
from bwa_ctrl import VERSIONS   # noqa: E402
from bwa_ctrl5 import ES8       # noqa: E402


class ES8D(ES8):
    def _changed(self, w): return self.lastw is None

    def why(self, w):
        """the check that would stop a probe start now (same order as ES8.observe); None = a probe may start."""
        if self.cand is not None or len(self.acc_cur) < self.P:
            return "not_ready"
        if self.wait > 0 and self.use_backoff:
            return "wait"
        if self.gate and self.i == self.o and w[0] * self.beta_d < w[1] / 2:
            return "gate"
        if self.eps is not None and self.ni < self.NI0:
            return "warmup"
        if self.eps is not None and self.B < 0:
            return "budget"
        return None


rd = gzip.open(bwa, "rt") if bwa.endswith(".gz") else open(bwa)
W = [json.loads(ln) for ln in rd]
vfin = dict(VERSIONS.get("v5.1", VERSIONS["v5+lag"])); vfin.update(jump=1.2, seq=True, hk=6.0)
c = ES8D(len(LADDER), origin=ORIGIN, sig=0.02, eps=0.0005, wtol=0.0, jlow=True, abort="B0", **vfin)
rung = c.setting((1.0, 1.0))
reasons = collections.Counter(); mism = 0; nobs = 0; probes = []; cur_probe = None; Bt = []; waits = []
obs_idx = [k for k, x in enumerate(W) if x["tv"] is not None and x["tl"] is not None]
for k in obs_idx:
    x = W[k]; w = tuple(x["w"])
    if LADDER[c.cur] != x["rung"]:
        mism += 1
    pre_cand = c.cand; pre_i = c.i; pre_aborts = c.aborts; pre_ref = list(c.acc_cur)
    c.observe(w, x["tv"], x["tl"]); nobs += 1
    if pre_cand is None and c.cand is None and len(c.acc_cur) >= c.P:
        # observe already appended and possibly decremented wait; re-evaluate the blocking check on the post state
        r = c.why(w) if c.wait == 0 else "wait"
        reasons[r or "lossmem"] += 1
    if pre_cand is None and c.cand is not None:
        reasons["started"] += 1
        cur_probe = dict(k=k, t=x["t"] - W[0]["t"], rung=LADDER[c.cand], frm=LADDER[pre_i], ref=pre_ref[-c.P:],
                         ref_k=[j for j in obs_idx if j < k][-c.P:], B0=round(c.B, 5), w=[round(v, 3) for v in w], win=[])
    elif cur_probe is not None and pre_cand is not None:
        cur_probe["win"].append(k)
        if c.cand is None:
            cur_probe["end"] = "abort(B<0)" if c.aborts > pre_aborts else ("accept" if c.i != pre_i else "reject")
            cur_probe["B1"] = round(c.B, 5); probes.append(cur_probe); cur_probe = None
    Bt.append(c.B); waits.append(c.wait)
    c.setting(w)
print(f"observed windows {nobs}; replay rung != logged rung: {mism} (0 = exact replay)")
print(f"probe-start decisions: {dict(reasons)}")
print(f"budget B: min {min(Bt):.4f}, share of observed windows with B < 0: {100 * sum(1 for b in Bt if b < 0) / len(Bt):.1f}%, "
      f"final {Bt[-1]:.4f}; backoff at end {c.backoff}, max wait {max(waits)}")
print(f"r = w_v/w_l (beta {c.beta_d}): share < 1/2 (gate) {100 * sum(1 for k in obs_idx if W[k]['w'][0] < W[k]['w'][1] / 2) / nobs:.2f}%, "
      f"share >= 1.2 {100 * sum(1 for k in obs_idx if W[k]['w'][0] >= 1.2 * W[k]['w'][1]) / nobs:.1f}% (jump is decided only once, "
      f"at the first setting((1,1)), because ES8n never re-decides on weight changes)")


def J(k): return W[k]["w"][0] * W[k]["tv"] + W[k]["w"][1] * W[k]["tl"]


print("probes:")
for p in probes:
    jr = S.mean(J(j) for j in p["ref_k"]); jp = S.mean(J(j) for j in p["win"])
    dv = S.mean(W[j]["tv"] for j in p["win"]) - S.mean(W[j]["tv"] for j in p["ref_k"])
    dl = S.mean(W[j]["tl"] for j in p["win"]) - S.mean(W[j]["tl"] for j in p["ref_k"])
    print(f"  t={p['t']:7.1f}s {p['frm']}->{p['rung']:5s} windows {len(p['win'])} end {p['end']:10s} B {p['B0']:+.4f}->{p['B1']:+.4f} "
          f"w {p['w']} J ref {jr:.3f} probe {jp:.3f} ({100 * (jp / jr - 1):+.1f}%) dT_v {dv:+.3f} dT_l {dl:+.3f}")
agg = collections.defaultdict(list)
for p in probes:
    agg[p["rung"]].append((S.mean(J(j) for j in p["win"]) / S.mean(J(j) for j in p["ref_k"]) - 1,
                           S.mean(W[j]["tv"] for j in p["win"]) - S.mean(W[j]["tv"] for j in p["ref_k"]),
                           S.mean(W[j]["tl"] for j in p["win"]) - S.mean(W[j]["tl"] for j in p["ref_k"])))
for r, v in agg.items():
    print(f"  paired vs preceding pmoe windows, {r}: n={len(v)} probes, dJ mean {100 * S.mean(a for a, _, _ in v):+.1f}%, "
          f"dT_v mean {S.mean(b for _, b, _ in v):+.3f}, dT_l mean {S.mean(d for _, _, d in v):+.3f}")
