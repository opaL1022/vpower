"""a0_identity.py -- token identity between serving arms (temperature 0): compare generated_texts request by request.
usage: python3 a0_identity.py <dir> mixed2048 mixfix2048 mixed2048_r2   (uses <arm>.warm.json and <arm>.solo.json)
warm = 64 prompts sent at once (mixed batches happen), solo = 64 prompts one at a time (no mixing)."""
import json, sys, os
d, a, b, c = sys.argv[1:5]
for phase in ("warm", "solo"):
    X = {k: json.load(open(os.path.join(d, f"{k}.{phase}.json")))["generated_texts"] for k in (a, b, c)}
    def cmp(p, q):
        same = sum(1 for x, y in zip(X[p], X[q]) if x == y)
        # first differing character position for differing pairs
        pos = [next((i for i, (u, v) in enumerate(zip(x, y)) if u != v), min(len(x), len(y))) for x, y in zip(X[p], X[q]) if x != y]
        return same, len(X[p]), pos
    for p, q in ((a, b), (a, c), (b, c)):
        s, n, pos = cmp(p, q)
        print(f"{phase}: {p} vs {q}: identical {s}/{n}" + (f"; first diff at char {sorted(pos)[:8]}" if pos else ""))
