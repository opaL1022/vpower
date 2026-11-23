#!/usr/bin/env python3
"""S37: how much of the allocated VRAM does an LLM server touch, per phase and window, at allocation and 2 MiB granularity?
Graph replays are mapped to buffers via the launches seen during capture. Touched bytes are a lower bound (pointers behind a
parameter and copies are not seen; extent of a pointer inside an allocation is unknown). Usage: analyze_vram.py <mlog> <phases>"""
import collections, sys
GR = 2 << 20
ph = [l.strip().split(",") for l in open(sys.argv[2]) if l.startswith("P,")]
ph = [(float(p[1]), p[2]) for p in ph]
alloc, freed, ev = {}, {}, []
capt = collections.defaultdict(set)  # stream -> pointers during capture
g2b, e2b = {}, {}
names = {}
nl = collections.Counter()
for line in open(sys.argv[1]):
    f = line.rstrip("\n").split(",")
    if (f[0] == "L" and len(f) < 7) or (f[0] in "ADEIG" and len(f) < 3):
        continue
    k = f[0]
    if k == "A":
        alloc[f[2]] = (float(f[1]), int(f[3]))
    elif k == "D":
        freed[f[2]] = float(f[1])
    elif k == "F":
        names[f[2]] = f[3]
    elif k == "L":
        ps = [tuple(x.split("+")) for x in f[6].split(";") if x.count("+") == 1] if len(f) > 6 else []
        nl["noparam" if f[5] != "0" else "param"] += 1
        nl["with_ptr" if ps else "no_ptr"] += 1
        if f[3] == "1":
            capt[f[4]].update(ps)
        else:
            ev.append((float(f[1]), set(ps), "L"))
    elif k == "E":
        g2b[f[3]] = capt.pop(f[2], set())
    elif k == "I":
        e2b[f[2]] = g2b.get(f[3], set())
    elif k == "G":
        ev.append((float(f[1]), e2b.get(f[2], set()), "G" if f[2] in e2b else "G?"))
t0 = ph[0][0]
size = {a: s for a, (t, s) in alloc.items()}
live = {a: s for a, s in size.items() if a not in freed}
tot = sum(live.values())
print(f"allocs {len(alloc)} live {len(live)} total {tot/2**30:.2f} GiB; launches {dict(nl)}; events {collections.Counter(e[2] for e in ev)}")
print("largest:", [f"{s/2**30:.2f}G" for s in sorted(live.values(), reverse=True)[:12]])
print("names:", list(names.values())[:6], "... n =", len(names))
for i, (t, nm) in enumerate(ph[:-1]):
    te = ph[i + 1][0]
    w = [e for e in ev if t <= e[0] < te]
    A, Gr = set(), set()
    for _, s, _k in w:
        for a, off in s:
            A.add(a)
            Gr.add((a, int(off, 16) // GR))
    print(f"{nm:7s} {te-t:5.1f}s events {len(w):6d} ({len(w)/(te-t):6.0f}/s) allocs touched {len(A):3d} = {sum(size.get(a,0) for a in A)/2**30:6.2f} GiB ({100*sum(size.get(a,0) for a in A)/max(tot,1):4.1f}%)  distinct 2MiB bases {len(Gr)}")
    gaps = sorted(b[0] - a[0] for a, b in zip(w, w[1:]))
    if gaps:
        print(f"        gap p50 {gaps[len(gaps)//2]*1e3:.2f} ms p99 {gaps[int(.99*len(gaps))]*1e3:.1f} ms max {gaps[-1]:.2f} s; share of time in gaps >100 ms {100*sum(g for g in gaps if g>.1)/(te-t):.0f}%, >1 s {100*sum(g for g in gaps if g>1)/(te-t):.0f}%")
# per allocation: touched in the active windows?
b = [e for e in ev if ph[1][0] <= e[0] < ph[2][0]]
cnt = collections.Counter(a for _, s, _k in b for a, _ in s)
print("bench6, largest allocs and how many events touch them:")
for a, s in sorted(live.items(), key=lambda x: -x[1])[:10]:
    print(f"  {s/2**30:7.2f} GiB  touched by {cnt[a]:6d} of {len(b)} events")
for W in (0.1, 1.0):
    ws = collections.defaultdict(set)
    for t, s, _k in b:
        for a, off in s:
            ws[int(t / W)].add(a)
    v = sorted(sum(size.get(a, 0) for a in x) / 2**30 for x in ws.values())
    if v:
        print(f"window {W}s touched GiB p10 {v[len(v)//10]:.2f} p50 {v[len(v)//2]:.2f} p90 {v[9*len(v)//10]:.2f} max {v[-1]:.2f}")
