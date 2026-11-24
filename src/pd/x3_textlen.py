"""x3_textlen.py -- real-text prompts with the SCOREBOARD length structure (for speculative decoding: acceptance
depends on the text, so random-ids cannot be used). Builds ShareGPT-format json files for sglang.bench_serving
(--dataset-name sharegpt --sharegpt-output-len <OL>; EOS is ignored by default, so outputs keep their length).
Each prompt = "Summarize and explain the following text:\n\n" + distinct passages of the local prose set
(x3_textset.py output, regenerated here with all passages), concatenated until >= the target token count, then cut
to exactly the target with the model tokenizer. Passages are drawn without replacement within a prompt; across
prompts they are reused (the local prose pool is finite: reported as `pool tokens`).
usage: python x3_textlen.py <passages.json> <tokenizer dir> <out prefix> [n=1200]  -> <prefix>_a.json (2048),
       _b.json (512), _c.json (8192)"""
import json, random, sys
from transformers import AutoTokenizer
src, tokdir, out = sys.argv[1], sys.argv[2], sys.argv[3]
n = int(sys.argv[4]) if len(sys.argv) > 4 else 1200
tok = AutoTokenizer.from_pretrained(tokdir)
pas = [d["conversations"][0]["value"].split("\n\n", 1)[1] for d in json.load(open(src))]
ids = [tok.encode(p, add_special_tokens=False) for p in pas]
head = tok.encode("Summarize and explain the following text:\n\n", add_special_tokens=False)
print(f"passages {len(pas)}, pool tokens {sum(map(len, ids))}")
for wl, L in (("a", 2048), ("b", 512), ("c", 8192)):
    rng = random.Random(7); data = []
    for i in range(n):
        order = rng.sample(range(len(ids)), len(ids)); t = list(head)
        for k in order:
            t += ids[k] + tok.encode("\n\n", add_special_tokens=False)
            if len(t) >= L:
                break
        t = t[:L - 1]   # the server adds a BOS-like special token? keep one token of headroom
        data.append({"id": f"{wl}{i}", "conversations": [{"from": "human", "value": tok.decode(t)}, {"from": "gpt", "value": "ok"}]})
    json.dump(data, open(f"{out}_{wl}.json", "w"))
    chk = [len(tok.encode(d["conversations"][0]["value"])) for d in data[:50]]
    print(f"{wl}: {n} prompts, target {L}, re-encoded length of first 50: min {min(chk)} max {max(chk)}")
