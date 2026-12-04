"""yld_place.py -- build the SM-axis placements of the BWA ladder from the per-node L2-side check (yld_side.side_check), instead of
the fixed table (pd/MEASURE.md "BWA 側別生成擺放", 2026-12-05). Background: the side map differs between nodes (hgpn003 agrees with the
table on 68/132 SMs; hgpn025/005/012 on 132/132); on hgpn003 the table's "concentrated" P64c is in fact 4/4 spread, which is why the
G2b smoke there showed no placement effect. Green contexts are built from 15 groups of 8 SMs + group 15 (12 SMs); on both measured
nodes every 8-SM group lies on one side (group 15 is mixed), so placements are chosen in whole groups.
  group_sides(side)            -> {g: 0/1 for side-homogeneous groups 0..14}, mixed groups listed separately
  make_placements(side, n=8)   -> dict(P64s=..., P64c=..., ok, why): P64s = n groups, n/2 per side, as many distinct GPCs as possible
                                  (GPC proxy = the group's GPC in the table: g < 8 -> g, else g - 7; not verified per node);
                                  P64c = n groups of one side (the side with more homogeneous groups; tie -> the side without group 0);
                                  each with a dummy group (disjoint, needed by vp_gc_streams) and its side counts.
  side_valid(res)              -> the side check is usable for placement (rc 0, gap_A >= 50, <= 2 ambiguous SMs), independent of
                                  whether it agrees with the table.
Self-test: python yld_place.py (uses the side maps of hgpn003 / hgpn012 recorded in results/yld/yk19s_971732 / yk19_971754).
"""
def grp_smids(g):
    if g < 8: b = 2 * g; return [b, b + 1, b + 16, b + 17, b + 32, b + 33, b + 48, b + 49]
    if g < 15: b = 64 + 2 * (g - 8); return [b, b + 1, b + 14, b + 15, b + 28, b + 29, b + 42, b + 43]
    return list(range(120, 132))
def gpc_proxy(g): return g if g < 8 else g - 7
def side_valid(res): return bool(res) and tuple(res.get("rc", (1, 1))) == (0, 0) and res.get("gap_A", 0) >= 50 and res.get("n_amb", 99) <= 2
def group_sides(side):
    side = {int(k): v for k, v in side.items()}; out = {}; mixed = []
    for g in range(15):
        v = {side.get(s) for s in grp_smids(g)}
        if len(v) == 1 and None not in v: out[g] = v.pop()
        else: mixed.append(g)
    return out, mixed
def _pick_spread(cands, k):
    """k groups from cands, distinct GPC proxies first, then lowest index."""
    chosen, used = [], set()
    for g in sorted(cands):
        if gpc_proxy(g) not in used and len(chosen) < k: chosen.append(g); used.add(gpc_proxy(g))
    for g in sorted(cands):
        if g not in chosen and len(chosen) < k: chosen.append(g)
    return chosen
def make_placements(side, n=8):
    gs, mixed = group_sides(side)
    by = {0: [g for g, v in gs.items() if v == 0], 1: [g for g, v in gs.items() if v == 1]}
    why = []
    if len(by[0]) < n // 2 or len(by[1]) < n // 2: why.append(f"not enough groups per side for a {n}/2 split: {len(by[0])}/{len(by[1])}")
    sp = sorted(_pick_spread(by[0], n // 2) + _pick_spread(by[1], n // 2))
    big = [s for s in (0, 1) if len(by[s]) >= n]
    if not big: why.append(f"no side has {n} homogeneous groups: {len(by[0])}/{len(by[1])}")
    cs = (max(big, key=lambda s: (len(by[s]), 0 not in by[s])) if big else max((0, 1), key=lambda s: len(by[s])))
    cc = sorted(_pick_spread(by[cs], n))
    def dummy(groups):
        for g in [14, 0] + list(range(15)):
            if g not in groups: return g
    def desc(groups):
        sm = [s for g in groups for s in grp_smids(g)]; sv = {int(k): v for k, v in side.items()}
        return dict(groups=groups, dummy=dummy(groups), n_sm=len(sm), side0=sum(1 for s in sm if sv.get(s) == 0),
                    side1=sum(1 for s in sm if sv.get(s) == 1), gpcs=sorted({gpc_proxy(g) for g in groups}))
    return dict(P64s=desc(sp), P64c=desc(cc), ok=not why, why=why, group_sides=gs, mixed=mixed)
if __name__ == "__main__":
    import json, os
    here = os.path.dirname(os.path.abspath(__file__))
    for d in ("yk19s_971732", "yk19_971754"):
        p = os.path.join(here, "../../results/yld", d, "ybw.jsonl")
        if not os.path.exists(p): print(f"{d}: missing"); continue
        for l in open(p):
            r = json.loads(l)
            if r.get("kind") == "side":
                pl = make_placements(r["side"])
                print(f"{d}: side check ok {r['ok']} -> placements ok {pl['ok']} {pl['why']}; mixed groups {pl['mixed']}")
                for k in ("P64s", "P64c"): print(f"   {k}: {pl[k]}")
                # what the fixed table would have given on this node
                sv = {int(a): b for a, b in r["side"].items()}
                for k, gr in (("table P64s", list(range(8))), ("table P64c", [1, 2, 3, 7, 8, 9, 10, 14])):
                    sm = [s for g in gr for s in grp_smids(g)]
                    print(f"   {k} on this node: side0 {sum(1 for s in sm if sv.get(s) == 0)} side1 {sum(1 for s in sm if sv.get(s) == 1)}")
