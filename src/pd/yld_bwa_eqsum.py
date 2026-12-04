import sys, runpy, io, contextlib, statistics as st
sys.argv = ["x", sys.argv[1]]
with contextlib.redirect_stdout(io.StringIO()):
    g = runpy.run_path("src/pd/yld_bwa_an.py")
A, REPS, ratio, lgbs = g["A"], g["REPS"], g["ratio"], g["lgbs"]
print("post hoc (not registered): equal-weight sum J = T_victim + T_load, T_load = load in-arm / load alone (inf or dinf), per rep")
for v, loads, base in [("s8x4", ["inf","c3000","c2400","c1800","c1100","c0500"], "inf"), ("v6_128", ["inf","c3000","c2400","c1800","c1100","c0500"], "inf"),
                       ("moe_128", ["inf","c3000","c2400","c1800","c1100","c0500"], "inf"),
                       ("pmoe", ["dinf","d1800","d1100","d0800","d0500"], "dinf"), ("pstr", ["dinf","d1800","d1100","d0800","d0500"], "dinf")]:
    out = []
    for l in loads:
        js = []
        for r in REPS:
            y = ratio(v, l, r); x = lgbs(v, l, r); a = lgbs("none", base, r)
            if y and x and a: js.append(y + x / a)
        if js: out.append((l, js))
    j0 = st.median(out[0][1])
    print(f"  {v:8s} " + "  ".join(f"{l} {st.median(js):.3f} [{min(js):.3f}-{max(js):.3f}] ({(st.median(js)/j0-1)*100:+.1f}%)" for l, js in out))
# gated per-sample check
print("gated vs capped: victim per-sample us_on (median per rep) and extra time over alone in units of alone")
for l in ["c1800","g1800","c0500","g0500","inf"]:
    for r in REPS:
        a = A[("s8x4","none")][r]["us_all"]; b = A[("s8x4",l)].get(r)
        if b: print(f"  {l} rep{r}: alone {a:.1f} us  on {b['us_on']:.1f} us  off {b.get('us_off')}  extra/alone {b['us_on']/a-1:.3f}  n_on {b['n_on']} n_off {b.get('n_off')}")
