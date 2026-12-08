"""x3_pool2.py -- prompt-pool family x3_pool2_<wl>_k<j>.json for the 4-GPU comparison (pd/MULTIGPU_4GPU_COMPARE.md section 3.1):
slices of PER[wl] prompts (a: 2000, c: 1200), j = 0..NSL-1, prompt index range j*PER .. j*PER+PER-1 of the deterministic
x3_textlen.py sequence (seed 7 per workload, same construction). Indices < 12000 are taken from the existing x3_pool_<wl>_k*.json
(slice k = indices k*1000 .. k*1000+999, built by x3_textlen.py n=12000 + x3_pool_extend.py); only indices >= 12000 are decoded
here. Reproduction check: for CHECK indices spread over 0..11999 the regenerated prompt must equal the existing one, else abort.
usage: python x3_pool2.py <x3 dir> <passages.json (x3_textlen input)> <tokenizer dir> [a=2000x9,c=1200x9]"""
import json, random, sys
from transformers import AutoTokenizer
x3, src, tokdir = sys.argv[1:4]
spec = sys.argv[4] if len(sys.argv) > 4 else "a=2000x9,c=1200x9"
L = {"a": 2048, "b": 512, "c": 8192}
tok = AutoTokenizer.from_pretrained(tokdir)
pas = [d["conversations"][0]["value"].split("\n\n", 1)[1] for d in json.load(open(src))]
ids = [tok.encode(p, add_special_tokens=False) for p in pas]
head = tok.encode("Summarize and explain the following text:\n\n", add_special_tokens=False)
sep = tok.encode("\n\n", add_special_tokens=False)
print(f"passages {len(pas)}, pool tokens {sum(map(len, ids))} (x3_textlen 12k run: 943 / 640267)")
assert len(pas) == 943 and sum(map(len, ids)) == 640267, "passage set differs from the one the existing pools were built from"
for item in spec.split(","):
    wl, rest = item.split("="); per, nsl = map(int, rest.split("x")); N = per * nsl
    old = []
    for k in range(12):
        old += json.load(open(f"{x3}/x3_pool_{wl}_k{k}.json"))
    assert len(old) == 12000
    check = set(range(0, 12000, 1499)) | {11999}
    rng = random.Random(7); out = []; nchk = 0
    for i in range(N):
        order = rng.sample(range(len(ids)), len(ids))
        if i < 12000 and i not in check:
            out.append(old[i]); continue
        t = list(head)
        for k in order:
            t += ids[k] + sep
            if len(t) >= L[wl]:
                break
        t = t[:L[wl] - 1]
        d = {"id": f"{wl}{i}", "conversations": [{"from": "human", "value": tok.decode(t)}, {"from": "gpt", "value": "ok"}]}
        if i < 12000:
            assert d["conversations"][0]["value"] == old[i]["conversations"][0]["value"], f"{wl}: index {i} does not reproduce"
            nchk += 1; out.append(old[i])
        else:
            out.append(d)
    print(f"{wl}: {N} prompts ({max(0, N - 12000)} new), reproduction check {nchk} / {len(check)} identical")
    for j in range(nsl):
        sl = out[j * per:(j + 1) * per]
        json.dump(sl, open(f"{x3}/x3_pool2_{wl}_k{j}.json", "w"))
        ln = [len(tok.encode(x["conversations"][0]["value"])) for x in sl[:20]]
        print(f"  wrote x3_pool2_{wl}_k{j}.json ({len(sl)} prompts; re-encoded length of first 20 min {min(ln)} max {max(ln)})")
