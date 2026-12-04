"""sm_place.py -- G3 SM-axis placements for serving (2026-12-05, user decision 1): two SM rungs for the prefill,
  pm@40 = prefill on 5 groups (40 SMs) spread over both L2 sides (3/2 by group, distinct GPC proxies first),
  part  = prefill on the complementary 11 groups (92 SMs, incl. the mixed group 15), i.e. the 40 SMs of pm@40 are left to decode.
Built from the per-node side check (src/pd/yld_side.side_check + yld_place.group_sides); if the check is not usable the fixed
table split (P40 = groups 0-4, part = 5-15, as the microbench) is returned and marked "side not verified".
split(side_res) -> dict(part=[groups], p40=[groups], src, p40_sides=(n0, n1), why)."""
import os, sys
_PD = os.environ.get("VP_BWA_CTRL_DIR") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pd")
if _PD not in sys.path: sys.path.insert(0, _PD)
import yld_place
def split(side_res, n40=5):
    if not yld_place.side_valid(side_res):
        return dict(part=list(range(5, 16)), p40=list(range(5)), src="table (side not verified)", p40_sides=None, why=["side check not usable"])
    gs, mixed = yld_place.group_sides(side_res["side"])
    by = {0: [g for g, v in gs.items() if v == 0], 1: [g for g, v in gs.items() if v == 1]}
    k0 = (n40 + 1) // 2 if len(by[0]) >= len(by[1]) else n40 // 2; k1 = n40 - k0
    why = []
    if len(by[0]) < k0 or len(by[1]) < k1: why.append(f"not enough homogeneous groups per side: {len(by[0])}/{len(by[1])}")
    p40 = sorted(yld_place._pick_spread(by[0], k0) + yld_place._pick_spread(by[1], k1))
    part = [g for g in range(16) if g not in p40]
    return dict(part=part, p40=p40, src="measured", p40_sides=(sum(1 for g in p40 if gs.get(g) == 0), sum(1 for g in p40 if gs.get(g) == 1)), why=why)
if __name__ == "__main__":
    import json
    here = os.path.dirname(os.path.abspath(__file__))
    for d in ("yk19s_971732", "yk19_971754", "yk20_971790"):
        p = os.path.join(here, "../../results/yld", d, "ybw.jsonl")
        if not os.path.exists(p): continue
        for l in open(p):
            r = json.loads(l)
            if r.get("kind") == "side":
                r["side"] = {int(k): v for k, v in r["side"].items()}; r.setdefault("rc", (0, 0)); print(d, split(r)); break
