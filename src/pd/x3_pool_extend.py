"""x3_pool_extend.py -- add prompt slices k8..k11 to the TEXTPOOL files (x3_pool_{a,b,c,m}_k*.json).
x3_textlen.py with seed 7 is deterministic, so regenerating with n=12000 reproduces the 8000 prompts of the current
pool (checked below against x3_pool_<wl>.json) and appends 4000 new ones; slice k = prompts k*1000 .. k*1000+999.
m slices: 800 prompts of b_k + 200 of c_k, shuffled (random.Random(100 + k)) -- same rule as the existing m slices.
usage: python x3_pool_extend.py <x3 dir> <prefix of the n=12000 x3_textlen.py output>"""
import json, random, sys
x3, pre = sys.argv[1], sys.argv[2]
new = {wl: json.load(open(f"{pre}_{wl}.json")) for wl in "abc"}
for wl in "abc":
    old = json.load(open(f"{x3}/x3_pool_{wl}.json"))
    same = sum(a["conversations"][0]["value"] == b["conversations"][0]["value"] for a, b in zip(old, new[wl]))
    print(f"{wl}: old {len(old)} new {len(new[wl])}; identical in the first {len(old)}: {same}")
    assert same == len(old), "regeneration does not reproduce the existing pool"
    oldtxt = set(d["conversations"][0]["value"] for d in old)
    for k in range(8, 12):
        s = new[wl][k * 1000:(k + 1) * 1000]
        assert len(s) == 1000
        dup = sum(d["conversations"][0]["value"] in oldtxt for d in s)
        json.dump(s, open(f"{x3}/x3_pool_{wl}_k{k}.json", "w"))
        print(f"  wrote x3_pool_{wl}_k{k}.json ({len(s)} prompts, {dup} also in k0..k7)")
for k in range(8, 12):
    b = new["b"][k * 1000:k * 1000 + 800]; c = new["c"][k * 1000:k * 1000 + 200]
    m = b + c; random.Random(100 + k).shuffle(m)
    json.dump(m, open(f"{x3}/x3_pool_m_k{k}.json", "w"))
    print(f"  wrote x3_pool_m_k{k}.json (800 b + 200 c)")
