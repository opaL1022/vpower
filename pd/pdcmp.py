#!/usr/bin/env python3
"""pdcmp.py A.jsonl B.jsonl -- compare streamed token ids (pdbench --save_tokens) request by request (matched by index i).
Prints: n compared, exact matches, first-divergence position distribution, fraction of identical tokens up to the first
divergence (greedy: after the first differing token the continuations are different texts)."""
import json, sys


def load(fn):
    out = {}
    for l in open(fn):
        d = json.loads(l)
        if "i" in d and "toks" in d and not d.get("err"):
            out[d["i"]] = d["toks"]
    return out


A, B = load(sys.argv[1]), load(sys.argv[2])
common = sorted(set(A) & set(B))
exact, firsts, lens = 0, [], []
for i in common:
    a, b = A[i], B[i]
    n = min(len(a), len(b))
    k = next((j for j in range(n) if a[j] != b[j]), None)
    if k is None and len(a) == len(b):
        exact += 1
    else:
        firsts.append(k if k is not None else n)
    lens.append(len(a))
firsts.sort()
print(f"{sys.argv[1].split('/')[-1]} vs {sys.argv[2].split('/')[-1]}: compared {len(common)}, exact {exact} "
      f"({100 * exact / max(1, len(common)):.0f}%), diverged {len(firsts)}; first-divergence positions "
      f"{firsts[:20]}{' ...' if len(firsts) > 20 else ''}; output len {min(lens) if lens else 0}-{max(lens) if lens else 0}")
