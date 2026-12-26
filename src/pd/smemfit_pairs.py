"""smemfit_pairs.py -- post-hoc (not preregistered) split of the decode loss by kernel pair, plus power. usage: python3 smemfit_pairs.py OUT"""
import json, os, statistics as st, sys
A = [json.loads(l) for l in open(os.path.join(sys.argv[1], "sf_main.jsonl"))]; A = [x for x in A if x["kind"] == "arm" and x["label"] != "warm"]
S = ("G1", "ATT", "G2", "MOE"); med = st.median
def al(bs, s): return med([x["dec_seg_us"][s]["all"][1] for x in A if x["label"] == f"D|bs{bs}"])
for bs in (32, 128): print("decode alone us bs", bs, {s: round(al(bs, s), 1) for s in S})
for T in (2048, 8192):
    for bs in (32, 128):
        print(f"\nT{T} bs{bs}: extra us per decode layer, by decode segment")
        for c in ("C72", "C48", "C96", "C80b", "C80c"):
            X = [x for x in A if x["label"] == f"P{T}:{c}|bs{bs}"]
            ex = {s: med([x["dec_seg_us"][s]["all"][1] for x in X]) - al(bs, s) for s in S}; tot = sum(ex.values())
            print(f"  {c:5s} { {s: round(v) for s, v in ex.items()} } total {tot:.0f}  MOE share {ex['MOE'] / tot:.0%}")
        X = [x for x in A if x["label"] == f"P{T}:C72|bs{bs}"]
        for s in S:
            o = {}
            for p in S:
                v = [x["dec_seg_us"][s]["on_" + p] for x in X]; v = [(n, m) for n, m in v if m]
                o[p] = f"{med([m for _, m in v]) / al(bs, s):.2f}x n{sum(n for n, _ in v)}" if v else "-"
            print(f"    slowdown of decode {s:4s} when >=90% covered by prefill", o)
print("\npower: W from the energy counter, mean clock, fraction of samples with sw_power_cap")
for lab in ["D|bs32", "D|bs128"] + [f"P{T}:{c}|alone" for T in (2048, 8192) for c in ("C72", "C80b")] + [f"P{T}:C72|bs{b}" for T in (2048, 8192) for b in (32, 128)]:
    X = [x for x in A if x["label"] == lab]
    print(f"{lab:18s} W {med([x['joule'] / x['secs'] for x in X]):.0f} clk {med([x['clk'] for x in X]):.0f} cap {med([x['cap_frac'] for x in X]):.2f}")
