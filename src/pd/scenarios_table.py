"""scenarios_table.py -- build pd/SCENARIOS.md body from results/a0/scen_*.md (score_multi.py outputs).
usage: python3 scenarios_table.py > table.md   (scenario list and job ids are below)"""
import re, sys
R = "/home/<user>/Documents/vpower/results/a0/"
ARMS = ["mixed4096", "mixed4096+EAGLE3", "pd_prio_go", "pd_prio_go+EAGLE3_sync"]
SC = [  # (label, file, {arm: job ids})
    ("(a) Poisson, hgpn075", "scen_a_poisson_hgpn075.md", dict.fromkeys(ARMS, "855448")),
    ("(b) Poisson, hgpn075", "scen_b_poisson_hgpn075.md", dict.fromkeys(ARMS, "855448")),
    ("(c) Poisson, hgpn075", "scen_c_poisson_hgpn075.md", dict.fromkeys(ARMS, "855449")),
    ("(a) Poisson, hgpn008 (replicate, 3 arms)", "scen_a_poisson_hgpn008.md", {"mixed4096": "853997", "mixed4096+EAGLE3": "854010", "pd_prio_go": "853997+854092"}),
    ("(b) Poisson, hgpn008 (replicate, 3 arms)", "scen_b_poisson_hgpn008.md", {"mixed4096": "853997+854092", "mixed4096+EAGLE3": "854010", "pd_prio_go": "853997+854092"}),
    ("(c) Poisson, hgpn008 (replicate, 3 arms)", "scen_c_poisson_hgpn008.md", {"mixed4096": "853998", "mixed4096+EAGLE3": "854010", "pd_prio_go": "853998"}),
    ("(d) Poisson, hgpn027", "scen_d_poisson.md", dict.fromkeys(ARMS, "856513")),
    ("(a) gamma CV4, hgpn072", "scen_a_gamma.md", {"mixed4096": "856572", "mixed4096+EAGLE3": "856572", "pd_prio_go": "856576", "pd_prio_go+EAGLE3_sync": "856576"}),
    ("(d) gamma CV4, hgpn072", "scen_d_gamma.md", {"mixed4096": "856654", "mixed4096+EAGLE3": "856654", "pd_prio_go": "856752", "pd_prio_go+EAGLE3_sync": "856752"}),
]

def parse(fn):
    fam, out, att = None, {}, {}
    for ln in open(R + fn):
        m = re.match(r"#### (.*)", ln)
        if m:
            fam = m.group(1); continue
        c = [x.strip() for x in ln.strip().strip("|").split("|")]
        if fam and len(c) == 3 and c[0] in ARMS:
            out.setdefault(fam, {})[c[0]] = (c[1], c[2])
        if fam and fam.startswith("attainment") and len(c) == 2 and c[0] in ARMS:
            att[c[0]] = c[1]
    return out, att

def val(s):  # -> (kind, x): num / lt / ge / none
    if s.startswith("<"): return ("lt", float(s[1:]))
    if s.startswith(">="): return ("ge", float(s[2:]))
    try: return ("num", float(s))
    except ValueError: return ("none", None)

def vs_mixed(s, ref):
    (k, x), (rk, rx) = val(s), val(ref)
    if k == "num" and rk == "num": return f"{(x / rx - 1) * 100:+.1f}%"
    if k == "num" and rk == "lt" and x >= rx: return f">{(x / rx - 1) * 100:+.1f}%"
    if k == "ge" and rk == "num" and x >= rx: return f">={(x / rx - 1) * 100:+.1f}%"
    if k == "lt" and rk == "num" and x <= rx: return f"<{(x / rx - 1) * 100:+.1f}%"
    return "n/a"

def winner(cells):
    best = None
    for a, s in cells.items():
        k, x = val(s)
        if k not in ("num", "ge"): continue
        beats = []
        for b, t in cells.items():
            if b == a: continue
            kb, xb = val(t)
            if kb == "num" and xb < x: beats.append((b, (x / xb - 1) * 100, ""))
            elif kb == "lt" and xb <= x: beats.append((b, (x / xb - 1) * 100, ">"))
            elif kb == "none": continue
            else: break
        else:
            if beats:
                ru = min(beats, key=lambda z: z[1])
                best = (f"tie (<2%): {a} {ru[2]}{ru[1]:+.1f}% over {ru[0]}" if ru[1] < 2 and not ru[2]
                        else f"**{a}** by {ru[2]}{ru[1]:+.1f}% over {ru[0]}")
    return best or "undetermined (bounds overlap / grid too high)"

ROWS = [("v1 tight", 0, "v1 tight @90%"), ("v1 tight", 1, "v1 tight @99%")]
for m in (2, 3, 5, 10):
    ROWS.append((f"sarathi m={m} (p90 / p99 TBT <= {m}*T_iter, queueing median < 2 s): largest passing rate", 1, f"Sarathi P99 TBT<={m}T_iter"))
    ROWS.append((f"sarathi m={m} (p90 / p99 TBT <= {m}*T_iter, queueing median < 2 s): largest passing rate", 0, f"Sarathi P90 TBT<={m}T_iter (extra)"))
for k in (2, 3, 5):
    ROWS += [(f"deadline k={k}", 0, f"deadline TBT_slo={k}T_iter @90%"), (f"deadline k={k}", 1, f"deadline TBT_slo={k}T_iter @99%")]
ROWS += [("joint (TTFT tight & p99 TBT<=5*T_iter)", 0, "joint @90%"), ("joint (TTFT tight & p99 TBT<=5*T_iter)", 1, "joint @99%")]

for lab, fn, jobs in SC:
    try:
        d, att = parse(fn)
    except FileNotFoundError:
        print(f"\n### {lab}\n\n(missing: {fn})"); continue
    arms = [a for a in ARMS if a in jobs]
    print(f"\n### {lab}\n\njob ids: " + "; ".join(f"{a} {jobs[a]}" for a in arms) + "\n")
    print("| SLO family | " + " | ".join(arms) + " | winner (margin vs runner-up) |")
    print("|--|" + "--:|" * len(arms) + "--|")
    for fam, i, name in ROWS:
        cells = {a: d.get(fam, {}).get(a, ("—", "—"))[i] for a in arms}
        ref = cells.get("mixed4096", "—")
        row = [cells[a] if a == "mixed4096" else f"{cells[a]} ({vs_mixed(cells[a], ref)})" for a in arms]
        print(f"| {name} | " + " | ".join(row) + f" | {winner(cells)} |")
    if att:
        print("\nattainment per offered rate (req/s), v1 tight / deadline k=3 / joint:\n")
        for a in arms:
            if a in att: print(f"- {a} ({jobs[a]}): {att[a]}")
