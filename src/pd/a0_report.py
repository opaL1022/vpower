"""a0_report.py -- A0 baseline table (SCOREBOARD v1) from results/a0/<TAG>_<jobid>/ directories.
TAGs: a0a1/a0a2 = workload (a) rep 1/2, a0b1/a0b2 = workload (b). One arm per directory.
Strongest baseline = the chunk arm with the highest mean tight-90% goodput when each arm is scored with its own solo;
then every arm is re-scored with that arm's rep-1 solo (SCOREBOARD: one set of thresholds for all arms).
usage: python3 a0_report.py results/a0 [--model 30b]
"""
import os, sys, glob, json, statistics, re
sys.path.insert(0, os.path.dirname(__file__))
import score as S


def num(g):
    try:
        return float(g.lstrip(">=<"))
    except Exception:
        return float("nan")


def arms_in(root, tag):
    """tag may be 'p1+p2' style already expanded by the caller; an arm found under a later prefix with a name already
    taken is kept as '<arm>@<prefix>' (e.g. a same-job repeat)."""
    out = {}
    for d in sorted(glob.glob(os.path.join(root, tag + "_*"))):
        for f in glob.glob(os.path.join(d, "*.solo.json")):
            arm = os.path.basename(f)[:-len(".solo.json")]
            out[arm] = d
    return out


def arms_multi(root, pres, wl, r):
    out = {}
    for i, pre in enumerate(pres):
        for arm, d in arms_in(root, f"{pre}{wl}{r}").items():
            out[arm if arm not in out else f"{arm}@{pre}"] = d
    return out


def base_of(arm):
    return arm.split("@")[0]


def cand(arm):
    """candidates for 'strongest baseline': SGLang-native configurations (chunked, mixed-chunk); not the FA3-patched
    arm (artifact repaired by us) and not pd_prio (our patch)."""
    pre = ("chunk", "mixed") if os.environ.get("A0_CAND", "chunk+mixed") == "chunk+mixed" else ("chunk",)
    if os.environ.get("A0_NOKNOB") and "_k" in arm:   # SCOREBOARD v2: knob / spec arms are never threshold candidates
        return False
    return "@" not in arm and arm.startswith(pre)


def main(root, pre="a0"):
    pres = pre.split("+")
    for wl in ("a", "b", "c"):
        reps = {r: arms_multi(root, pres, wl, r) for r in (1, 2)}
        if not reps[1]:
            continue
        # pick the strongest baseline among chunk arms. Scoring each arm with its own solo favours arms whose solo is
        # slow (looser thresholds, e.g. overlap off), so: rank all chunk arms under the strictest thresholds (the chunk
        # arm with the fastest solo TPOT), take the best one, and use ITS solo for the final table.
        solos = {arm: S.solo_vals(os.path.join(d, base_of(arm) + ".solo.json")) for arm, d in reps[1].items() if cand(arm)}
        # strictest thresholds = component-wise minimum over the candidates' solos (TTFT_solo and TPOT_solo may come
        # from different arms, e.g. mixed2048 has the fastest TPOT_solo but a 2-chunk TTFT_solo on 2048-token inputs)
        strict = "min(candidates)"
        solos[strict] = {k: min(v[k] for a, v in solos.items() if a != strict) for k in ("ttft", "tpot", "titer")}
        own = {}
        for arm, d in reps[1].items():
            if not cand(arm) or arm == strict:
                continue
            vals = [num(S.score_arm(reps[r][arm], base_of(arm), solos[strict])["gp7.5_90"]) for r in (1, 2) if arm in reps[r]]
            own[arm] = statistics.mean(vals)
        best = max(own, key=own.get)
        solo = solos[best]
        print(f"\n## workload ({wl})  {dict(a='in 2048 / out 256', b='in 512 / out 512', c='in 8192 / out 256')[wl]}")
        print(f"strictest thresholds = component-wise min of candidate solos (chunk*, mixed*): TTFT_solo {solos[strict]['ttft']*1e3:.1f} ms, TPOT_solo {solos[strict]['tpot']*1e3:.2f} ms; ranking under them (tight 90%, mean of reps): "
              + ", ".join(f"{a} {v:.2f}" for a, v in sorted(own.items(), key=lambda x: -x[1])))
        print(f"strongest baseline: {best}")
        print(f"thresholds from {best} rep-1 solo: TTFT_solo {solo['ttft']*1e3:.1f} ms, TPOT_solo {solo['tpot']*1e3:.2f} ms, "
              f"T_iter {solo['titer']*1e3:.2f} ms -> tight {7.5*solo['ttft']*1e3:.0f} ms / {7.5*solo['tpot']*1e3:.1f} ms, "
              f"loose {10*solo['ttft']*1e3:.0f} / {10*solo['tpot']*1e3:.1f} ms, TBT p99 {5*solo['titer']*1e3:.1f} / {25*solo['titer']*1e3:.1f} ms\n")
        print("| arm | goodput tight 90% (rep1 / rep2) | loose 90% | tight 99% | loose 99% | good tok/s tight 90% | cap m=5 | cap m=25 | node (rep1/rep2) |")
        print("|--|--|--|--|--|--|--|--|--|")
        allres = {}
        for arm in sorted(reps[1], key=lambda a: (not a.startswith("chunk"), a.endswith("_noov"), int(re.sub(r"\D", "", base_of(a)) or 0), a)):
            rs = []
            for r in (1, 2):
                if arm in reps[r]:
                    rs.append((r, S.score_arm(reps[r][arm], base_of(arm), solo), reps[r][arm]))
            allres[arm] = rs
            def cell(k):
                v = [x[1][k] for x in rs]
                diff = ""
                if len(v) == 2 and not any(c in "".join(v) for c in "<>"):
                    diff = f" (Δ {abs(num(v[0]) - num(v[1])):.2f})"
                return " / ".join(v) + diff
            g = [x[1]["gtok7.5_90"] for x in rs]
            nodes = []
            for _, _, d in rs:
                o = glob.glob(os.path.join(d, "*.out"))
                n = ""
                if o:
                    m = re.search(r"== node (\S+)", open(o[0]).read())
                    n = m.group(1).replace("25a-", "") if m else ""
                nodes.append(n)
            print(f"| {arm} | {cell('gp7.5_90')} | {cell('gp10_90')} | {cell('gp7.5_99')} | {cell('gp10_99')} | "
                  f"{' / '.join(f'{x:.0f}' if x else '—' for x in g)} | {cell('cap5')} | {cell('cap25')} | {'/'.join(nodes)} |")
        if best != strict:
            print(f"\nsame arms under the strictest thresholds ({strict}: TTFT_solo {solos[strict]['ttft']*1e3:.1f} ms, "
                  f"TPOT_solo {solos[strict]['tpot']*1e3:.2f} ms): goodput tight 90% / tight 99% / loose 90% (rep1 / rep2)")
            print("| arm | tight 90% | tight 99% | loose 90% |")
            print("|--|--|--|--|")
            for arm, rs in allres.items():
                xs = [S.score_arm(reps[r][arm], base_of(arm), solos[strict]) for r in (1, 2) if arm in reps[r]]
                print(f"| {arm} | {' / '.join(x['gp7.5_90'] for x in xs)} | {' / '.join(x['gp7.5_99'] for x in xs)} | {' / '.join(x['gp10_90'] for x in xs)} |")
        # compact table at one reference load (below saturation for most arms)
        refr = float(os.environ.get(f"A0_REF_{wl.upper()}", dict(a="13", b="15", c="2")[wl]))
        print(f"\nat the reference load {refr:g} req/s (rep 1 / rep 2): output tok/s, TTFT p50 / p99 (ms), TPOT p50 (ms), P99 TBT (ms)")
        print("| arm | tok/s | TTFT p50 | TTFT p99 | TPOT p50 | P99 TBT |")
        print("|--|--|--|--|--|--|")
        for arm, rs in allres.items():
            ps = [next((p for p in x[1]["pts"] if abs(p["rate"] - refr) < 1e-6), None) for x in rs]
            if not ps[0]:
                continue
            c = lambda k, sc, fm: " / ".join(fm.format(p[k] * sc) for p in ps if p)
            print(f"| {arm} | {c('tok_s', 1, '{:.0f}')} | {c('ttft_p50', 1e3, '{:.0f}')} | {c('ttft_p99', 1e3, '{:.0f}')} | {c('tpot_p50', 1e3, '{:.1f}')} | {c('tbt_p99', 1e3, '{:.1f}')} |")
        # per-point detail table (rep1) at the rates nearest the tight crossing
        print("\nper rate point (rep 1; rep 2 in parentheses): out tok/s, TTFT p50/p99, TPOT p50/p99, P99 TBT (ms)")
        print("| arm | rate | tok/s | att tight | TTFT p50 / p99 | TPOT p50 / p99 | P99 TBT |")
        print("|--|--:|--:|--:|--|--|--:|")
        for arm, rs in allres.items():
            p1 = {p["rate"]: p for p in rs[0][1]["pts"]}
            p2 = {p["rate"]: p for p in rs[1][1]["pts"]} if len(rs) > 1 else {}
            for rate in sorted(p1):
                a = p1[rate]; b = p2.get(rate)
                f2 = lambda k, s=1e3, fmt="{:.0f}": fmt.format(a[k] * s) + (f" ({fmt.format(b[k]*s)})" if b else "")
                print(f"| {arm} | {rate:g} | {f2('tok_s', 1)} | {f2('att7.5', 100, '{:.1f}%')} | {f2('ttft_p50')} / {f2('ttft_p99')} | "
                      f"{f2('tpot_p50', 1e3, '{:.1f}')} / {f2('tpot_p99', 1e3, '{:.1f}')} | {f2('tbt_p99', 1e3, '{:.1f}')} |")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "a0")
