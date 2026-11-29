"""scenarios_table.py -- build pd/SCENARIOS.md body from results/a0/scen_*.md (score_multi.py outputs).
usage: python3 scenarios_table.py > table.md   (scenario list and job ids are below)"""
import re, sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scen_defs import SCEN, NOTES
try:
    from scen_defs import SUPERSEDED
except ImportError:
    SUPERSEDED = {}
R = "/home/<user>/Documents/vpower/results/a0/"
ARMS = ["mixed4096", "chunk4096", "pd_prio_g", "mixed4096+EAGLE3", "pd_prio_go", "pd_prio_go+EAGLE3", "pd_prio_go+EAGLE3_sync", "chunk4096+ngram", "pd_prio_go+ngram", "pd_spread40_go", "pd_prio_go+chunk4096", "pd_prio_go+chunk4096+SJF", "native_pd_timeslice", "native_pd_mps50", "native_pd_timeslice+EAGLE3", "native_pd_mps50+EAGLE3", "mixed4096 (control)", "muxwise_pub"]
SC = [(sc["label"], f"scen_{k}.md", {a: v[2] for a, v in sc["arms"].items()}, k) for k, sc in sorted(SCEN.items(), key=lambda kv: (-3 if kv[0].startswith("F3") else -2 if kv[0].startswith("F2") else -1 if kv[0].startswith("F") else 0 if kv[0].startswith(("D", "J", "B")) else 1 if kv[0].startswith(("C", "E")) else 2)) if not k.endswith("_mux")]
MUX = {k[:-4]: k for k in SCEN if k.endswith("_mux")}   # MuxWise scenario (own same-job mixed control) per main scenario
TOKEN_FAMS = ("sarathi", "deadline", "joint")  # families whose value depends on the TBT mode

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
            if kb == "num" and xb <= x: beats.append((b, (x / xb - 1) * 100, ""))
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

for lab, fn, jobs, key in SC:
    try:
        d, att = parse(fn)
        dt, _ = parse(fn.replace(".md", ".token.md"))
    except FileNotFoundError:
        print(f"\n### {lab}\n\n(missing: {fn})"); continue
    arms = [a for a in ARMS if a in jobs]
    main = list(arms)   # winner is decided among the same-job arms only
    if key in MUX:
        try:
            dm, attm = parse(f"scen_{MUX[key]}.md"); dmt, _ = parse(f"scen_{MUX[key]}.token.md")
            for fam in dm: d.setdefault(fam, {}).update(dm[fam])
            for fam in dmt: dt.setdefault(fam, {}).update(dmt[fam])
            att.update(attm); jm = {a: v[2] for a, v in SCEN[MUX[key]]["arms"].items()}; jobs.update(jm)
            arms += [a for a in ARMS if a in jm]
        except FileNotFoundError:
            pass
    print(f"\n### {lab}\n" + (f"\n{SUPERSEDED[key]}\n" if key in SUPERSEDED else "") + "\njob ids: " + "; ".join(f"{a} {jobs[a]}" for a in arms) + "\n")
    print("| SLO family | " + " | ".join(arms) + " | winner among the same-job arms (margin vs runner-up) | 判定 | jobs |")
    print("|--|" + "--:|" * len(arms) + "--|--|--|")
    jl = "／".join(dict.fromkeys(f"{jobs[a]}" for a in arms))
    for fam, i, name in ROWS:
        cells = {a: d.get(fam, {}).get(a, ("—", "—"))[i] for a in arms}
        tok = {a: dt.get(fam, {}).get(a, ("—", "—"))[i] for a in arms}
        ref = cells.get(main[0], "—"); refm = cells.get("mixed4096 (control)", "—")
        def cell(a):
            if a == main[0] or a == "mixed4096 (control)": c = cells[a]
            elif a == "muxwise_pub": c = f"{cells[a]} ({vs_mixed(cells[a], refm)} vs control)"
            else: c = f"{cells[a]} ({vs_mixed(cells[a], ref)})"
            if fam.startswith(TOKEN_FAMS) and tok[a] != cells[a]: c += f" [token: {tok[a]}]"
            return c
        w = winner({a: cells[a] for a in main})
        note = next((t for (k, pre), t in NOTES.items() if k == key and name.startswith(pre)), None)
        if note: w = note
        status = "判不出" if (w.startswith(("undetermined", "判不出"))) else "已判出"
        print(f"| {name} | " + " | ".join(cell(a) for a in arms) + f" | {w} | {status} | {jl} |")
    if att:
        print("\nattainment per offered rate (req/s), v1 tight / deadline k=3 / joint:\n")
        for a in arms:
            if a in att: print(f"- {a} ({jobs[a]}): {att[a]}")
