"""mk_phase_trace.py -- phase-shift trace for the 4-GPU comparison (pd/MULTIGPU_4GPU_COMPARE.md section 3.1).
Segments alternate C (prefill-heavy: x3_pool_c prompts, 8192 tokens, output OUT_C) and B (decode-heavy: x3_pool2_b prompts, 512 tokens,
output OUT_B), starting with C; NSEG segments of about SEG_S seconds each: segment count = round(SEG_S * rate of that phase).
Writes into <out dir>:
  ph_trace.json  ShareGPT-format, in send order; the "gpt" turn is a filler text that re-encodes to exactly the output length
                 (bench_serving takes the output length from the completion when --sharegpt-output-len is not given)
  ph_sched.json  [[count, rate], ...] for clienthook53 VP_RATE_SCHEDULE
  ph_solo.json   warm / solo set: 32 C + 32 B prompts in C B B C order (each round-robin instance gets 16 + 16), same output lengths (SLO reference covers both lengths)
  ph_times.json  arrival offsets (s) of every trace request (seed PH_TSEED, default 1000)
  ph_meta.json   segments (phase, first index, count, rate), parameters, prompt sources
No prompt is reused (abort if a pool runs out; the registered rate range needs at most C 4,064 / B 16,160).
Every entry is checked: prompt tokens + output tokens <= CTXLEN (else bench_serving would drop it and shift the schedule) and the
filler re-encodes to exactly the output length.
usage: python mk_phase_trace.py <out dir> <x3 dir> <tokenizer dir> <rate_c> <rate_b> [seg_s=120] [nseg=6] [out_c=128] [out_b=1024]
       [ctxlen=9216]"""
import json, os, sys
from transformers import AutoTokenizer
od, x3, tokdir = sys.argv[1:4]
rc, rb = float(sys.argv[4]), float(sys.argv[5])
seg_s = float(sys.argv[6]) if len(sys.argv) > 6 else 120.0
nseg = int(sys.argv[7]) if len(sys.argv) > 7 else 6
out_c = int(sys.argv[8]) if len(sys.argv) > 8 else 128
out_b = int(sys.argv[9]) if len(sys.argv) > 9 else 1024
ctx = int(sys.argv[10]) if len(sys.argv) > 10 else 9216
assert rc > 0 and rb > 0, "rates must be > 0"
tok = AutoTokenizer.from_pretrained(tokdir)
pool = {"C": json.load(open(f"{x3}/x3_pool_c.json")), "B": []}   # C: 8000 prompts; B: x3_pool2_b_k0..8 (18,000, x3_pool2.py b=2000x9)
for j in range(9):
    pool["B"] += json.load(open(f"{x3}/x3_pool2_b_k{j}.json"))
assert len(pool["C"]) == 8000 and len(pool["B"]) == 18000, {k: len(v) for k, v in pool.items()}
OUT = {"C": out_c, "B": out_b}
fill = {}
for ph, n in OUT.items():   # a filler that re-encodes to exactly n tokens
    for piece in (" ok", " the", " a", "."):
        txt = piece * n
        if len(tok.encode(txt, add_special_tokens=False)) == n:
            fill[ph] = txt; break
    assert ph in fill, f"no filler re-encodes to {n} tokens"
cur = {"C": 0, "B": 0}


def take(ph):
    assert cur[ph] < len(pool[ph]), f"{ph} pool exhausted ({len(pool[ph])} prompts): no prompt is reused"   # registered range: C <= 0.7*16, B <= 0.7*64
    d = pool[ph][cur[ph]]; cur[ph] += 1
    p = d["conversations"][0]["value"]
    pl = len(tok.encode(p))
    assert pl + OUT[ph] <= ctx, f"{ph} prompt {pl} + {OUT[ph]} > ctx {ctx}"
    return {"id": f"ph{ph}{cur[ph] - 1}", "conversations": [{"from": "human", "value": p}, {"from": "gpt", "value": fill[ph]}]}, pl


trace, sched, segs = [], [], []
for s in range(nseg):
    ph = "C" if s % 2 == 0 else "B"; r = rc if ph == "C" else rb
    n = max(1, round(seg_s * r))
    segs.append({"seg": s, "phase": ph, "first": len(trace), "count": n, "rate": r})
    for _ in range(n):
        trace.append(take(ph)[0])
    sched.append([n, r])
solo = []
for i in range(32):   # C B B C C B B C ...: with round robin (even -> instance 0, odd -> instance 1) each instance gets 16 C + 16 B
    for ph in (("C", "B") if i % 2 == 0 else ("B", "C")):   # (J2 990764's C B C B order put every C on instance 0: TPOT 3.68 vs 3.47 was C vs B)
        solo.append(take(ph)[0])
os.makedirs(od, exist_ok=True)
json.dump(trace, open(f"{od}/ph_trace.json", "w")); json.dump(sched, open(f"{od}/ph_sched.json", "w"))
json.dump(solo, open(f"{od}/ph_solo.json", "w"))
# ph_times.json: the trace's arrival times, built once (multi-client replay deals these to the clients, section 9.5). Gap before
# request j+1 ~ Exp(1 / rate of the segment holding j+1) -- the same rule clienthook53's VP_RATE_SCHEDULE applied -- seed TSEED.
import numpy as _np
_rs = _np.random.RandomState(int(os.environ.get("PH_TSEED", "1000"))); _t = [0.0]; _rate_of = []
for n_, r_ in sched:
    _rate_of += [r_] * n_
for j in range(1, len(trace)):
    _t.append(_t[-1] + _rs.exponential(1.0 / _rate_of[j]))
json.dump([round(x, 6) for x in _t], open(f"{od}/ph_times.json", "w"))
json.dump({"segments": segs, "rate_c": rc, "rate_b": rb, "seg_s": seg_s, "out_c": out_c, "out_b": out_b, "ctxlen": ctx,
           "times_seed": int(os.environ.get("PH_TSEED", "1000")), "sources": {"C": "x3_pool_c.json", "B": "x3_pool2_b_k0..8.json"}, "fillers": {k: v[:8] for k, v in fill.items()}},
          open(f"{od}/ph_meta.json", "w"), indent=1)
dur = sum(n / r for n, r in sched)
print(f"trace {len(trace)} requests, {nseg} segments {[(x['phase'], x['count'], x['rate']) for x in segs]}, nominal {dur:.0f} s; "
      f"solo {len(solo)}; prompts used C {cur['C']} B {cur['B']}")
