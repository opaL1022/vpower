"""Generate src/pyhook47/ph41tb.py from src/pyhook46/ph41t.py (pyhook46 itself is not modified). 0 SU; run once, commit both.
pd/MULTIGPU_P2_DESIGN.md 43: the TP2 hook (ph41t = pyhook41 + agreement points) + make_ph41y's runtime decode-yield k, with the
yield decision reading only agreed / rank-identical values. Every substitution is asserted to match exactly once, so a changed
ph41t makes this script fail instead of producing a silently different hook.
  B1  module global _VP_YK = [k, idle yield seconds, the scheduler, decode-idle probe] (make_ph41y 1)
  B2  the overlap loop publishes VP_PF_YIELD_K into _VP_YK[0] (if not already set) and the scheduler into _VP_YK[2] (make_ph41y 2)
  B3  S11 kept (static VP_PF_YIELD_K / VP_PF_PWR_W / VP_PF_PAUSE still refused with tp > 1) + VP_PF_TRIG != 0 refused with tp > 1
      (len(waiting_queue) is read mid-iteration, after process_input_requests -- not covered by the loop-top snapshot); VP_BWA=1
      without an installed BWA layer (a refused configuration raised inside sitecustomize, which site only prints) fails here. The only
      tp > 1 yield source left is _VP_YK[0], written solely by tp2_route's agreed-rung callback on the main thread (bwa_tp2).
  B4  yield condition: _VP_YK[0] instead of the local pf_k (make_ph41y 2)
  B5  yield condition: "the in-flight prefill is not mergeable" from the loop-top snapshot (_t2.sg("jm", job): agreed value for
      the snapshotted job, False on every rank for any other object) instead of the live done / event query (tp 1: sg reads live)
  B6  idle-yield clock start (make_ph41y 3)
  B7  local wait after the (agreed) decision kept as is + idle-yield time accounting (make_ph41y 3); the wait length / exit is
      rank-local, which only shifts wall time: the next snap resynchronises
  B8  comment at the kst["since"] update: it depends only on agreed / rank-identical state
With tp 1, _VP_YK[0] fixed at VP_PF_YIELD_K and no BWA layer the generated hook behaves as pyhook44's ph41y on the overlap path.
usage: python3 make_ph41tb.py   (prints the md5 of the source and of the output)
"""
import hashlib
import os

here = os.path.dirname(os.path.abspath(__file__))
src = os.path.join(here, "..", "pyhook46", "ph41t.py")
dst = os.path.join(here, "ph41tb.py")
s = open(src).read()
SUBS = [
    # B1
    ("_VP_INFLIGHT = [0]\n",
     "_VP_INFLIGHT = [0]\n_VP_YK = [0, 0.0, None, None]   # pyhook47 (as pyhook44): runtime decode-yield k, idle yield seconds, the scheduler, decode-idle probe\n"),
    # B2
    ('        pf_k = int(os.environ.get("VP_PF_YIELD_K", "0"))\n',
     '        pf_k = int(os.environ.get("VP_PF_YIELD_K", "0"))\n'
     '        _VP_YK[0] = _VP_YK[0] or pf_k; _VP_YK[2] = self   # pyhook47 (as pyhook44)\n'),
    # B3
    ('        _t2.forbid_tp(pf_k > 0 or pf_pw > 0 or pf_pause, "decode-yield knobs (VP_PF_YIELD_K / VP_PF_PWR_W / VP_PF_PAUSE)")   # pyhook46\n',
     '        _t2.forbid_tp(pf_k > 0 or pf_pw > 0 or pf_pause, "decode-yield knobs (VP_PF_YIELD_K / VP_PF_PWR_W / VP_PF_PAUSE)")   # pyhook46\n'
     '        _t2.forbid_tp(pf_trig != 0, "VP_PF_TRIG != 0 (len(waiting_queue) mid-iteration is not agreed)")   # pyhook47 B3\n'
     '        if os.environ.get("VP_BWA") == "1" and _t2.RG["apply"] is None:   # pyhook47 B3: site swallows sitecustomize errors\n'
     '            raise RuntimeError("pyhook47: VP_BWA=1 but the BWA layer is not installed (refused configuration or import error: "\n'
     '                               "see \'Error in sitecustomize\' / [vp_bwa] lines above)")\n'
     '        # pyhook47 B3: with tp > 1 the decode-yield k comes only from _VP_YK[0], set by the agreed BWA rung (tp2_route.snap ->\n'
     '        # bwa_tp2 callback, main thread, same value on every rank in the same iteration)\n'),
    # B4
    ('            if (((pf_k > 0 and kst["since"] >= pf_k) or',
     '            if (((_VP_YK[0] > 0 and kst["since"] >= _VP_YK[0]) or'),
    # B5
    ('                    and job is not None and not (job["done"].is_set() and job["ev"].query())\n'
     '                    and len(self.waiting_queue) >= pf_trig',
     '                    and job is not None and not _t2.sg("jm", job)   # pyhook47 B5: agreed loop-top snapshot, not the live flags\n'
     '                    and len(self.waiting_queue) >= pf_trig'),
    # B6
    ('                kst["since"] = 0\n                kst["yields"] += 1\n                if rq:\n',
     '                kst["since"] = 0\n                kst["yields"] += 1\n'
     '                _ty0 = None if (_VP_YK[3] is not None and not _VP_YK[3]()) else time.perf_counter()   # pyhook47 (as pyhook44)\n'
     '                if rq:\n'),
    # B7
    ('                while time.perf_counter() < _te and not (job["done"].is_set() and job["ev"].query()):\n'
     '                    time.sleep(0.0003)\n                last = None\n                continue\n',
     '                while time.perf_counter() < _te and not (job["done"].is_set() and job["ev"].query()):   # local wait (B7)\n'
     '                    if _ty0 is None and _VP_YK[3]():   # pyhook47 (as pyhook44): decode stream became idle\n'
     '                        _ty0 = time.perf_counter()\n'
     '                    time.sleep(0.0003)\n'
     '                if _ty0 is not None:   # pyhook47 (as pyhook44)\n'
     '                    _VP_YK[1] += time.perf_counter() - _ty0\n'
     '                last = None\n                continue\n'),
    # B8
    ('                kst["since"] = kst["since"] + 1 if job is not None else 0\n',
     '                # pyhook47 B8: kst["since"] is reset only by an (agreed) yield above and advanced here once per launched decode\n'
     '                # step; both depend only on agreed / rank-identical state (the yield decision, job is not None -- set / cleared\n'
     '                # only by agreed launch / merge decisions -- and the running batch being non-empty), so it is rank-identical.\n'
     '                kst["since"] = kst["since"] + 1 if job is not None else 0\n'),
]
for a, b in SUBS:
    n = s.count(a)
    assert n == 1, f"pattern found {n} times (expected 1): {a[:100]!r}"
    s = s.replace(a, b)
assert "(pf_k > 0 and kst" not in s
# the overlap loop's yield condition no longer reads the live event; the only live query left is the local wait (B7) and the
# non-overlap loop's merge (that loop refuses tp > 1, S11)
assert s.count('job["ev"].query()') == 2, s.count('job["ev"].query()')
assert 'not (job["done"].is_set() and job["ev"].query())\n                    and len(self.waiting_queue)' not in s
hdr = ("# GENERATED by src/pyhook47/make_ph41tb.py from src/pyhook46/ph41t.py (md5 %s) -- do not edit; regenerate.\n"
       % hashlib.md5(open(src, "rb").read()).hexdigest())
open(dst, "w").write(hdr + s)
print("source md5", hashlib.md5(open(src, "rb").read()).hexdigest(), "output md5", hashlib.md5(open(dst, "rb").read()).hexdigest(),
      "substitutions", len(SUBS))
