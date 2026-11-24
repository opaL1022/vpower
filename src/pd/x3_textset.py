"""x3_textset.py -- a local "real text" prompt set in ShareGPT format for sglang.bench_serving (no ShareGPT on nano4):
technical prose from the venv's *.md / *.rst / *.txt files, cut into ~2,500-character passages, each turned into
"Summarize and explain the following text:\n\n<passage>". Deterministic (sorted file list, fixed seed).
usage: python x3_textset.py <site-packages dir> <out.json> [n=600]"""
import glob, json, os, random, sys
root, out = sys.argv[1], sys.argv[2]; n = int(sys.argv[3]) if len(sys.argv) > 3 else 600
files = sorted(f for ext in ("md", "rst", "txt") for f in glob.glob(os.path.join(root, "**", f"*.{ext}"), recursive=True)
               if os.path.getsize(f) > 4000 and "LICENSE" not in os.path.basename(f).upper())
chunks = []
for f in files:
    try: t = open(f, errors="ignore").read()
    except Exception: continue
    t = " ".join(t.split())
    for i in range(0, len(t) - 2500, 2500):
        c = t[i:i + 2500]
        w = c.split()
        prose = sum(1 for x in w if x.isalpha() and x.islower() and len(x) <= 12) / max(1, len(w))
        if prose > 0.6 and 4 <= len(c) / max(1, len(w)) <= 8: chunks.append(c)   # natural-language prose only
random.Random(5).shuffle(chunks)
data = [{"id": str(i), "conversations": [{"from": "human", "value": "Summarize and explain the following text:\n\n" + c},
                                          {"from": "gpt", "value": "ok"}]} for i, c in enumerate(chunks[:n])]
json.dump(data, open(out, "w")); print(f"{len(files)} files, {len(chunks)} passages, wrote {len(data)}")
