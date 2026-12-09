"""x3_pool_extend3.py -- slices k12..k15 for a, b, c and m (ladder amendment A3, 12-09). Same rules as x3_pool_extend.py / extend2:
x3_textlen.py seed 7 with n=16000 is deterministic; every EXISTING slice file x3_pool_{a,b,c}_k*.json must be reproduced exactly
(asserted before anything is written); existing files are never rewritten. m slice k = 800 prompts of b_k + 200 of c_k, shuffled
with random.Random(100 + k) (rule of x3_pool_extend.py); existing m slices are checked against that rule where b_k / c_k exist.
usage: python x3_pool_extend3.py <x3 dir> <prefix of the n=16000 x3_textlen.py output>"""
import hashlib, json, os, random, sys
x3, pre = sys.argv[1], sys.argv[2]
new = {wl: json.load(open(f"{pre}_{wl}.json")) for wl in "abc"}
for wl in "abc":
    assert len(new[wl]) >= 16000
    for k in range(16):
        p = f"{x3}/x3_pool_{wl}_k{k}.json"; s = new[wl][k * 1000:(k + 1) * 1000]
        if os.path.exists(p):
            old = json.load(open(p))
            same = sum(a["conversations"][0]["value"] == b["conversations"][0]["value"] for a, b in zip(old, s))
            assert len(old) == len(s) == same, f"{wl} k{k}: not reproduced ({same}/{len(old)})"
        else:
            json.dump(s, open(p, "w"))
            print(f"  wrote x3_pool_{wl}_k{k}.json sha256 {hashlib.sha256(open(p, 'rb').read()).hexdigest()[:16]}")
    print(f"{wl}: every existing slice reproduced exactly")
for k in range(16):
    m = new["b"][k * 1000:k * 1000 + 800] + new["c"][k * 1000:k * 1000 + 200]; random.Random(100 + k).shuffle(m)
    p = f"{x3}/x3_pool_m_k{k}.json"
    if os.path.exists(p):
        old = json.load(open(p))
        assert [d["conversations"][0]["value"] for d in old] == [d["conversations"][0]["value"] for d in m], f"m k{k}: rule mismatch"
    else:
        json.dump(m, open(p, "w"))
        print(f"  wrote x3_pool_m_k{k}.json sha256 {hashlib.sha256(open(p, 'rb').read()).hexdigest()[:16]}")
print("m: every existing slice matches the rule")
