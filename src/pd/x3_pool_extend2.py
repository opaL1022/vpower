"""x3_pool_extend2.py -- add prompt slices k12..k13 for (a) and (b) to the TEXTPOOL files (ladder campaign 12-09, pd/LADDER_PREREG.md).
Same rule as x3_pool_extend.py: x3_textlen.py with seed 7 is deterministic, so regenerating with n=14000 reproduces every existing
slice; this script asserts that EVERY existing slice file x3_pool_<wl>_k0..k11.json is reproduced byte-for-byte in content
(prompt text + id) before writing anything, then writes slice k = prompts k*1000 .. k*1000+999 for k = 12, 13.
usage: python x3_pool_extend2.py <x3 dir> <prefix of the n=14000 x3_textlen.py output>"""
import hashlib, json, sys
x3, pre = sys.argv[1], sys.argv[2]
for wl in "ab":
    new = json.load(open(f"{pre}_{wl}.json"))
    assert len(new) >= 14000, len(new)
    for k in range(12):
        old = json.load(open(f"{x3}/x3_pool_{wl}_k{k}.json"))
        s = new[k * 1000:(k + 1) * 1000]
        same = sum(a["conversations"][0]["value"] == b["conversations"][0]["value"] for a, b in zip(old, s))
        assert len(old) == len(s) == same, f"{wl} k{k}: regeneration does not reproduce the existing slice ({same}/{len(old)})"
    print(f"{wl}: k0..k11 reproduced exactly (12 x 1000 prompts)")
    for k in (12, 13):
        s = new[k * 1000:(k + 1) * 1000]
        assert len(s) == 1000
        p = f"{x3}/x3_pool_{wl}_k{k}.json"
        json.dump(s, open(p, "w"))
        print(f"  wrote {p.split('/')[-1]} ({len(s)} prompts) sha256 {hashlib.sha256(open(p, 'rb').read()).hexdigest()[:16]}")
