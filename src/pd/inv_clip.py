"""Recompute the (c) invariant with intervals clipped to windows (12-05 night, pyhook45 steplog `dl`/`ye`).
Decode step k: start = max(launch_k, end_{k-1}) (the stream is serial), end = start + gpu ms; yield: [end - ms, end].
Per window [t - dt, t]: busy = clipped decode + clipped yield; reports, for windows with a (logged) yield in ph2, the ratio
logged (bd + yms) / dt vs clipped (decode + yield) / dt, and the overlap of the clipped intervals (should be 0).
usage: python3 inv_clip.py <steplog.jsonl> <bwa.jsonl>"""
import json, sys
S = [json.loads(x) for x in open(sys.argv[1])]; W = [json.loads(x) for x in open(sys.argv[2])]
st = []
for w in S:
    for (b, g), t in zip(w.get('d', []), w.get('dl', [])): st.append((t, g / 1e3))
st.sort(); D = []; prev = -1e18
for t, g in st:
    s = max(t, prev); D.append((s, s + g)); prev = s + g
Y = sorted((e - ms / 1e3, e) for w in S for e, ms in w.get('ye', []))
def clip(iv, a, b, j0):
    tot = 0.0; j = j0
    while j < len(iv) and iv[j][0] < b:
        tot += max(0.0, min(b, iv[j][1]) - max(a, iv[j][0])); j += 1
    return tot
import bisect
ds = [s for s, _ in D]; ys = [s for s, _ in Y]; de = [e for _, e in D]; ye = [e for _, e in Y]
n = len(W); lg = cl = dtt = ov = 0.0; nw = 0
for w in W[2 * n // 3:]:
    if not (w.get('yms', 0) > 0 and w['cont']): continue
    b = w['t']; a = b - w['dt']
    jd = max(0, bisect.bisect_left(de, a)); jy = max(0, bisect.bisect_left(ye, a))
    cd = clip(D, a, b, jd); cy = clip(Y, a, b, jy)
    # overlap between clipped decode and yield intervals in the window
    for k in range(jy, len(Y)):
        if Y[k][0] >= b: break
        ya, yb = max(a, Y[k][0]), min(b, Y[k][1])
        if yb > ya: ov += clip(D, ya, yb, max(0, bisect.bisect_left(de, ya)))
    lg += w['bd'] + w['yms']; cl += (cd + cy) * 1e3; dtt += w['dt'] * 1e3; nw += 1
print(f"ph2 yield windows {nw}: logged (bd+yms)/dt {lg / dtt:.3f}  clipped (decode+yield)/dt {cl / dtt:.3f}  decode-yield overlap {ov * 1e3:.0f} ms")
