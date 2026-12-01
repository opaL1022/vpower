"""yld_lat_an.py -- tables for yld_lat.py (decode-side interference tolerance). usage: python yld_lat_an.py DIR
Per victim x load (median over reps of per-rep values):
  t_alone   victim time alone (load none, same rep; us, or ns/hop for chase)
  on/alone  victim time inside prefill bursts / alone           (>1 = slowed)
  off/alone victim time outside bursts in the same arm / alone  (should be ~1; if not, something persistent, e.g. clock)
  spin      spin-victim on/alone for that load and rep (clock / isolation control)
  norm      on/alone / spin
  GB/s      streamer bandwidth alone -> on; ratio = GB/s on / alone (= 1 / (on/alone))
  MHz/W/cap nvidia-smi over the arm (mixes on and off windows); cap = reasons & 0x4 seen
"""
import json, statistics, sys, collections
R = [json.loads(l) for l in open(sys.argv[1].rstrip("/") + "/ylat.jsonl") if l.strip()]
main = [r for r in R if r.get("tag") != "pilot"]
pil = [r for r in R if r.get("tag") == "pilot"]
def med(x):
    x = [v for v in x if v is not None]
    return statistics.median(x) if x else None
def f(v, n=3): return "-" if v is None else (f"{v:.{n}f}" if isinstance(v, float) else str(v))
alone = {(r["victim"], r["rep"]): r for r in main if r["load"] == "none" and r["victim"] != "none"}
def tval(r, key):   # chase: ns/hop; others: us
    if r["victim"].startswith("chase"):
        return {"us_on": r.get("ns_hop_on"), "us_off": r.get("ns_hop_off"), "us_all": r.get("ns_hop_all")}[key]
    return r.get(key)
spin = {}
for r in main:
    if r["victim"] == "spin" and r["load"] != "none" and ("spin", r["rep"]) in alone and r.get("us_on"):
        spin[(r["load"], r["rep"])] = r["us_on"] / alone[("spin", r["rep"])]["us_all"]
print("pilot:")
for r in pil:
    print(f"  spin|{r['load']}: us_all {f(r.get('us_all'),1)} us_on {f(r.get('us_on'),1)} duty {r['duty']} MHz {r.get('smi_MHz')} min {r.get('smi_MHz_min')} W {r.get('power_W')} max {r.get('power_max_W')} reasons {r.get('reasons')}")
print(f"duty used in main: {sorted(set(tuple(r['duty']) for r in main))}")
clk = collections.defaultdict(list)   # in-burst SM clock from the chase's clock64 / %globaltimer
for r in main:
    if r["victim"].startswith("chase") and r.get("cyc_hop_on") and r.get("ns_hop_on"): clk[r["load"]].append(r["cyc_hop_on"] / r["ns_hop_on"] * 1e3)
    if r["victim"].startswith("chase") and r["load"] == "none": clk["none"].append(r["cyc_hop_all"] / r["ns_hop_all"] * 1e3)
print("in-burst SM MHz (chase clock64/globaltimer): " + ", ".join(f"{k} {statistics.median(v):.0f}" for k, v in sorted(clk.items())))
loads = sorted({r["load"] for r in main if r["load"] != "none"})
victims = list(dict.fromkeys(r["victim"] for r in main if r["victim"] != "none"))
cell = collections.defaultdict(list)
for r in main:
    if r["victim"] == "none" or r["load"] == "none": continue
    a = alone.get((r["victim"], r["rep"]))
    if not a: continue
    ta = tval(a, "us_all"); on = tval(r, "us_on"); off = tval(r, "us_off")
    sr = spin.get((r["load"], r["rep"]))
    cell[(r["victim"], r["load"])].append(dict(ta=ta, on=on / ta if on else None, off=off / ta if off else None,
        norm=(on / ta / sr) if (on and sr) else None, sr=sr, gba=a.get("GBs_all"), gbo=r.get("GBs_on"), mhz=r.get("smi_MHz"),
        mhzmin=r.get("smi_MHz_min"), w=r.get("power_W"), wmax=r.get("power_max_W"), cap=r.get("cap"), non=r.get("n_on"), noff=r.get("n_off"),
        reps=r["rep"]))
print("\n| victim | load | t_alone | on/alone | off/alone | spin | norm | GB/s alone->on | n_on/n_off | MHz p50 (min) | W mean (max) | cap |")
print("|--|--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--|")
for v in victims:
    for l in loads:
        c = cell.get((v, l))
        if not c: continue
        g = lambda k: med([x[k] for x in c])
        gb = f"{g('gba'):.0f} -> {g('gbo'):.0f}" if g("gba") and g("gbo") else "-"
        print(f"| {v} | {l} | {f(g('ta'),1)} | {f(g('on'))} | {f(g('off'))} | {f(g('sr'))} | {f(g('norm'))} | {gb} | "
              f"{sum(x['non'] or 0 for x in c)}/{sum(x['noff'] or 0 for x in c)} | {f(g('mhz'),0)} ({f(min(x['mhzmin'] or 9e9 for x in c),0)}) | "
              f"{f(g('w'),0)} ({f(max(x['wmax'] or 0 for x in c),0)}) | {'Y' if any(x['cap'] for x in c) else ''} |")
print("\nper-rep on/alone (spread):")
for (v, l), c in cell.items():
    print(f"  {v}|{l}: " + " ".join(f(x["on"]) for x in c))
print("\nprefill per call (us): alone (victim none) vs with each victim, median over reps")
pre = collections.defaultdict(list)
for r in main:
    if r["load"] != "none" and r.get("pre_call_us"): pre[(r["load"], r["victim"])].append(r["pre_call_us"])
for l in loads:
    b = med(pre.get((l, "none"), []))
    row = [f"{v}:{med(pre[(l, v)]) / b:.3f}" for v in victims if (l, v) in pre and b]
    print(f"  {l}: alone {f(b,1)} | " + " ".join(row))
