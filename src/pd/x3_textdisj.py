"""x3_textdisj.py -- real-text prompts like x3_textlen.py, but every passage is used at most once in the whole file
(no prompt shares text with another): checks whether ngram acceptance is inflated by passage reuse.
usage: python x3_textdisj.py <passages.json> <tokenizer dir> <out.json> <target tokens> <n prompts>"""
import json, random, sys
from transformers import AutoTokenizer
src, tokdir, out, L, n = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
tok = AutoTokenizer.from_pretrained(tokdir)
pas = [d["conversations"][0]["value"].split("\n\n", 1)[1] for d in json.load(open(src))]
ids = [tok.encode(p, add_special_tokens=False) for p in pas]
head = tok.encode("Summarize and explain the following text:\n\n", add_special_tokens=False)
sep = tok.encode("\n\n", add_special_tokens=False)
order = list(range(len(ids))); random.Random(11).shuffle(order)
data, k = [], 0
while len(data) < n and k < len(order):
    t = list(head)
    while len(t) < L and k < len(order):
        t += ids[order[k]] + sep; k += 1
    if len(t) < L:
        break
    t = t[:L - 1]
    data.append({"id": f"d{len(data)}", "conversations": [{"from": "human", "value": tok.decode(t)}, {"from": "gpt", "value": "ok"}]})
json.dump(data, open(out, "w"))
print(f"{len(data)} disjoint prompts of {L} tokens from {k} of {len(ids)} passages")
