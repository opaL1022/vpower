#!/usr/bin/env python3
"""pq3_plan.py -- turn pq3 `map` output into a GPC partition and pick free sets for the shape arms.

usage: pq3_plan.py MAP_JSONL [OBSERVED_SETS_JSON]
prints one JSON line: groups (union-find over SMs that shared a cluster), SCAT (5 SMs, at most 2 per group,
spread over >=4 groups -- no group gets 4), GRP4 (the SMs of one observed cluster-4 placement), and for each
observed hang free set the max number of its SMs that fall in one group on THIS GPU.
"""
import json
import sys

par = {}


def find(x):
    par.setdefault(x, x)
    while par[x] != x:
        par[x] = par[par[x]]
        x = par[x]
    return x


def union(a, b):
    ra, rb = find(a), find(b)
    if ra != rb:
        par[ra] = rb


grp4 = None
for line in open(sys.argv[1]):
    try:
        r = json.loads(line)
    except ValueError:
        continue
    if r.get("mode") != "map":
        continue
    for c in r["clusters"]:
        c = [x for x in c if x >= 0]
        for x in c:
            find(x)
        for x in c[1:]:
            union(c[0], x)
        if r["K"] == 4 and grp4 is None and len(c) == 4:
            grp4 = sorted(c)

groups = {}
for x in list(par):
    groups.setdefault(find(x), []).append(x)
groups = sorted((sorted(v) for v in groups.values()), key=lambda v: v[0])
gid = {x: i for i, g in enumerate(groups) for x in g}

# SCAT: 2 SMs from the largest group, then 1 SM from each of the next 3 groups (5 free SMs, like the real hangs)
order = sorted(range(len(groups)), key=lambda i: -len(groups[i]))
scat = []
if len(order) >= 4:
    scat = groups[order[0]][-2:] + [groups[order[1]][-1], groups[order[2]][-1], groups[order[3]][-1]]

obs = []
if len(sys.argv) > 2:
    for s in json.load(open(sys.argv[2])):
        cnt = {}
        for x in s:
            cnt[gid.get(x, -1)] = cnt.get(gid.get(x, -1), 0) + 1
        obs.append({"set": s, "max_in_one_group": max(cnt.values()), "unmapped": cnt.get(-1, 0)})

print(json.dumps({"mode": "plan", "n_mapped": len(gid), "n_groups": len(groups),
                  "group_sizes": [len(g) for g in groups], "groups": groups,
                  "SCAT": ",".join(map(str, sorted(scat))), "GRP4": ",".join(map(str, grp4 or [])),
                  "observed": obs}))
