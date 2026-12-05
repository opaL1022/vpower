"""0-SU check of the (c) yield invariant 1.06-1.07 (12-05): is it double counting, or the attribution of a yield to the window in
which it ends? The yield loop (ph41y) sleeps up to min(50 ms, decode step) and adds the whole interval to _VP_YK[1] when it
ends; the hook takes the difference per 50 ms window, so a yield that started in window i-1 is credited to window i. Grouping
windows by "yield > 0" then selects windows that carry part of the previous window's time.
Prints per third of the run: (1) the smoke_check grouping (yield windows only), (2) all contended windows pooled, (3) each yield
window together with the window before it (the interval the credited yield can have started in).
usage: python3 inv_attrib.py <bwa.jsonl> [...]"""
import json, sys
for f in sys.argv[1:]:
    W = [json.loads(x) for x in open(f)]
    n = len(W)
    for ph in range(3):
        I = range(ph * n // 3, (ph + 1) * n // 3)
        y = [i for i in I if W[i].get('yms', 0) > 0 and W[i]['cont']]
        allc = [i for i in I if W[i]['cont']]
        def r(ix):
            s = sum(W[i]['bd'] + W[i].get('yms', 0) for i in ix); d = sum(W[i]['dt'] * 1e3 for i in ix)
            return s / d if d else float('nan')
        pair = sorted(set(y) | {i - 1 for i in y if i - 1 >= 0})
        print(f"{f.split('/')[-3]}/{f.split('/')[-2]} ph{ph}: yield-only {r(y):.3f} (n {len(y)})  all contended {r(allc):.3f}  yield+previous {r(pair):.3f}")
