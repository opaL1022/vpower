"""z-set analysis (docs section 5.3): s = Lm_on(BTZ) / Lm_on(BT) per cell, per rep and median.
Lm_on = 1 - (decode ref mean layer time in the same rep) / (mean layer time of layers >= 90% overlapped)."""
import json, sys, statistics as st, collections
d = sys.argv[1]
A = [r for r in map(json.loads, open(f"{d}/ba_main.jsonl")) if r.get("kind") == "arm"]
ref = collections.defaultdict(list)
for a in A:
    if a["label"].startswith("D|"): ref[(a["rep"], a["bs"])].append(a["dec_mean_us"])
ref = {k: st.mean(v) for k, v in ref.items()}
V = collections.defaultdict(list); L = collections.defaultdict(list); G = collections.defaultdict(list)
for a in A:
    if a["bs"] and not a["label"].startswith("D|"):
        r = ref[(a["rep"], a["bs"])]; L[a["label"]].append(round(1 - r / a["dec_mean_us"], 3))
        if a.get("on", {}).get("n", 0) >= 20: V[a["label"]].append(round(1 - r / a["on"]["mean"], 3))
        G[a["label"]].append(a.get("on", {}).get("n", 0))
print("label | Lm_on per rep | median | L per rep")
for k in sorted(V): print(f"{k:24s} {V[k]} {st.median(V[k]):.3f} {L[k]}")
print("\nverdict s = Lm_on(BTZ)/Lm_on(BT): >=0.7 residency/slot, <=0.3 bytes, else mixed")
for bs in (32, 128):
    for z, b in (("BTZ2048", "BT2048"), ("BTZc05", "BTc05"), ("BTZ8192", "BT8192")):
        for dd in ("1.00", "0.55"):
            kz, kb = f"{z}|d{dd}|bs{bs}", f"{b}|d{dd}|bs{bs}"
            if kz in V and kb in V:
                mz, mb = st.median(V[kz]), st.median(V[kb]); s = mz / mb if mb > 0.02 else float("nan")
                v = "residency/slot" if s >= 0.7 else "bytes" if s <= 0.3 else "mixed"
                flip = [x for x in V[kz] + V[kb] if abs(x - (mz if x in V[kz] else mb)) > 0.15]
                print(f"bs{bs} {z}/{b} d{dd}: {mz:.3f}/{mb:.3f} s={s:.2f} -> {v}" + (f" [rep flips {flip}]" if flip else ""))
