"""g2split_post.py -- post-hoc (not preregistered): extra decode time by the prefill kernel that is running when each decode op starts. usage: python3 g2split_post.py OUT"""
import json, os, statistics as st, sys
A = [json.loads(l) for l in open(os.path.join(sys.argv[1], "g2_main.jsonl"))]; A = [x for x in A if x["kind"] == "arm" and x["label"] != "warm"]; med = st.median
PH = ("G1", "ATT", "G2", "CP", "sort", "up", "act", "down", "red")
def alone(k, r): X = [x["seg"] for x in A if x["label"] == f"D|{k}" and x["rep"] == r]; return {s: st.mean(x[s]["mean"] for x in X) for s in X[0]}
for T in (2048, 8192):
    x = [y for y in A if y["label"] == f"P{T}:C72:n|alone"][0]; print(f"prefill alone T{T} us", {k: round(v) for k, v in x["pre_seg_us"].items()})
for dv, pv in (("Cf", "c"), ("N", "n")):
    print(f"\n# decode {dv}, prefill {pv}: us per decode layer (median over reps); rows = decode op, columns = prefill kernel running at its start")
    for T in (2048, 8192):
        for bs in (32, 128):
            X = [y for y in A if y["label"] == f"P{T}:C72:{pv}|{dv}{bs}"]; tab = {}
            for y in X:
                b = alone(f"{dv}{bs}", y["rep"])
                for s, e in y["seg"].items():
                    for p in PH: tab.setdefault((s, p), []).append((e["at"][p][0] * (e["at"][p][1] - b[s]) if p in e["at"] else 0) / e["n"])
            tot = sum(med(v) for v in tab.values()); col = {p: sum(med(v) for (s, q), v in tab.items() if q == p) for p in PH}
            print(f"T{T} bs{bs} total {tot:.0f} | by prefill kernel", {p: f"{v:.0f} ({v / tot:.0%})" for p, v in col.items() if abs(v) >= 1})
            for s in ("q1", "dg1", "att", "q2", "dg2", "cp", "moe"):
                if (s, "G1") in tab: print(f"     {s:4s}", {p: round(med(tab[s, p])) for p in PH if abs(med(tab[s, p])) >= 1}, "sum", round(sum(med(tab[s, p]) for p in PH)))
