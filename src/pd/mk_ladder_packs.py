"""mk_ladder_packs.py -- pack files of the 12-09 single-GPU ladder campaign (pd/LADDER_PREREG.md). Deterministic; rerun = same bytes.
usage: python mk_ladder_packs.py <out dir>
Writes pack_lad_<wl><rep>.lst (8 lines, line i -> GPU i via pack5.job.sh), pack_lad_x1.lst (8), pack_lad_x2.lst (4),
pack_lad_smoke.lst (3). Arm -> GPU rotation: rep r uses the rep-1 order rotated left by 3*(r-1)."""
import os, sys

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
V = "/work/$USER/vp"
COMMON = (f"LPCHECK=1 VP_PD_ADAPT_T=5 TEXT=1 TEXTPOOL=1 VP_DG_SMS_TABLE=1 MAXRUN=256 MOECFG={V}/moecfg_tuned NSOLO=64 "
          "HWAIT=1500 SRV_TO=3300 BTO=900 KEEPTEXT=0 JSRV=jsrv54.job.sh")
# workload grids: the 975988 / 976076 points keep their positions (seed 1000+j, prompt slice k by phase index); new points appended
WL = {
    "a": dict(w="a", grid='LRATES="1 2.5 5 8" LNREQ=300 RATES_a="11 12 13 14 15 16 18 20" NREQ=1000',
              ref="972794_g0_mixed_a", tpot="27.1", ttft="281"),
    "b": dict(w="b", grid='LRATES="2 5 9 14" LNREQ=300 RATES_b="16 19 22 25 28 31" NREQ=1000',
              ref="974967_g0_mixed_b", tpot="27.1", ttft="281"),
    "c": dict(w="c", grid='LRATES="0.5 1 1.75" LNREQ=150 RATES_c="3 3.5 4 4.5 5" NREQ=400',
              ref="972794_g4_mixed_c", tpot="28.2", ttft="1090"),
    "d": dict(w="m", grid='LRATES="1 2 3 4" LNREQ=300 RATES_m="5 6.5 8 9.5 11 12.5" NREQ=600',
              ref="974967_g4_mixed_d", tpot="27.1", ttft="281"),
}
PD = "pdpriogo_p256_v3_kE"
ARM = {   # ladder label -> (arm string, hook, BWA?)
    "B0":   ("mixed4096_p256_v3", "pyhook41", False),
    "B0+S": ("mixed4096_p256_v3_kQ3", "pyhook41", False),
    "L1":   ("pdpriogoe_p256_v3_kL_kI_kC", "pyhook41", False),
    "L2":   (f"{PD}_kL_kI_kC", "pyhook41", False),
    "L3":   (f"{PD}_kL_kI_kV4096_kO_kX4_kC", "pyhook41", False),
    "L3+S": (f"{PD}_kQ3_kL_kI_kV4096_kO_kX4_kC", "pyhook41", False),
    "L4":   (f"{PD}_kL_kI_kV4096_kO_kX4_kC_kcM2b", "pyhook45", True),
    "L4+S": (f"{PD}_kQ3_kL_kI_kV4096_kO_kX4_kC_kcM2b", "pyhook45", True),
    "L4+S55": (f"{PD}_kQ3_kL_kI_kV4096_kO_kX4_kC_kcM2b", "pyhook55", True),   # amendment A1: BWA wired for EAGLE3
    # architecture-table arms (n=1)
    "M2048": ("mixed2048_p256_v3", "pyhook41", False),
    "M1024": ("mixed1024_p256_v3", "pyhook41", False),
    "MUX":   ("muxwise_p256_v3", "pyhook41", False),
    "SEMI":  ("npdmps50_p256_v3", "pyhook41", False),
    "GC40":  ("pdspread40_p256_v3", "pyhook41", False),
    "L3c":   (f"{PD}_kL_kI_kV4096_kX4_kC", "pyhook41", False),   # (d) only: adaptive chunk without short-first
}
FREE = {1: "M2048", 2: "M1024", 3: "MUX"}
REP1_S = {"a": "GC40", "b": "GC40", "c": "GC40", "d": "M2048"}   # amendment A1   # the L2 slot on (a)(b)(c), where L2 == L3 (pd/LADDER_PREREG.md section 3)


# amendment A3 (12-09): grid ceilings found in rep 1 -> points appended at the END of the grid for reps 2-3 (earlier points keep
# their positions / seeds / prompt slices)
EXT = {"a": ("11 12 13 14 15 16 18 20", "11 12 13 14 15 16 18 20 22 24")}


def grid(wl, ext):
    g = WL[wl]["grid"]
    if ext and wl in EXT:
        g = g.replace(EXT[wl][0], EXT[wl][1])
    return g


def line(wl, lab, tag, extra="", ext=False):
    a, hook, bwa = ARM[lab]; w = WL[wl]
    e = f"TAG={tag} {COMMON} WLS=\"{w['w']}\" {grid(wl, ext)} HOOK={hook}"
    if bwa:
        e += f" BWA_SLO_TPOT={w['tpot']} BWA_SLO_TTFT={w['ttft']} BWA_SLO_REF={V}/g3/ref/{w['ref']}.solo.json"
    if extra:
        e += " " + extra
    return f"10|{e} ARMS=\"{a}\"|jsrvm2.job.sh"


def write(name, lines):
    with open(os.path.join(out, name), "w") as f:
        f.write("\n".join(lines) + "\n")


ORDER = ["B0", "B0+S", "L1", "L2", "L3", "L3+S", "L4", "L4+S"]
for rep in (1, 2, 3):
    for wl in "abcd":
        labs = [FREE[rep] if (x == "L2" and wl != "d") else x for x in ORDER]
        if rep > 1:    # amendment A2: re-smoke 996959 passed -> L4+S on pyhook55 in reps 2-3
            labs = ["L4+S55" if x == "L4+S" else x for x in labs]
        if rep == 1:   # amendment 12-09 A1: L4+S (BWA not wired for EAGLE3, smoke 996936) -> architecture arm in rep 1
            labs = [REP1_S[wl] if x == "L4+S" else x for x in labs]
        s = 3 * (rep - 1); labs = labs[s:] + labs[:s]
        write(f"pack_lad_{wl}{rep}.lst", [line(wl, x, f"lad{wl}{rep}", ext=rep > 1) for x in labs])
# amendment A2: X1 = semi-PD on (a)(b)(c) + catch-up L4+S rep 1 for all four workloads + (d) mixed1024; X2 = rest of (d)
write("pack_lad_x1.lst", [line(wl, "SEMI", f"ladx1{wl}") for wl in "abc"] + [line(wl, "L4+S55", f"ladx1{wl}") for wl in "abcd"] +
      [line("d", "M1024", "ladx1d")])
write("pack_lad_x2.lst", [line("d", x, "ladx2d") for x in ("MUX", "SEMI", "GC40", "L3c")] +
      [line("a", "B0+S", "ladx2a", ext=True)])   # A3: rep-1 catch-up of B0+S (a) on the extended grid (same traces as reps 2-3)
# amendment A4 (12-09, user decision: n=1, reps 2-3 deferred): the remaining arms once each, in two 8-GPU jobs. rep2 (a) 997141 already
# covers M1024 (a), L4+S (a) and B0+S (a) 22/24. (a) lines use the A3 extended grid (first 8 points identical to rep 1).
write("pack_lad_y1.lst", [line(wl, "L4+S55", f"lady1{wl}") for wl in "bc"] + [line(wl, "M1024", f"lady1{wl}") for wl in "bc"] +
      [line(wl, "MUX", f"lady1{wl}", ext=True) for wl in "abc"] + [line("a", "SEMI", "lady1a", ext=True)])
write("pack_lad_y2.lst", [line("d", x, "lady2d") for x in ("L4+S55", "M1024", "MUX", "SEMI", "GC40", "L3c")] +
      [line(wl, "SEMI", f"lady2{wl}") for wl in "bc"])
# smoke (a): L1 at r8 / r14; L4+S at r8 / r14 / r16 (one full N=500 block with misses); L4+S pinned at Y1 (yield mechanics under EAGLE3)
SG = 'LRATES="" LNREQ=300 RATES_a="8 14 16" NREQ=1000'
sm = []
for lab, ex in (("L1", ""), ("L4+S", ""), ("L4+S", "BWA_FIXED=Y1")):
    l = line("a", lab, "ladsm").replace(WL["a"]["grid"], SG).replace("KEEPTEXT=0", "KEEPTEXT=1")
    if ex:
        l = l.replace(" ARMS=", f" {ex} ARMS=")
    sm.append(l)
write("pack_lad_smoke.lst", sm)
# amendment A1 re-smoke (a), 2 GPUs: L4+S on pyhook55 at r8 / r14 / r16 (one N=500 block with misses); pinned Y1 at r14 only (300 req)
sm2 = [line("a", "L4+S55", "ladsm2").replace(WL["a"]["grid"], SG).replace("KEEPTEXT=0", "KEEPTEXT=1"),
       line("a", "L4+S55", "ladsm2").replace(WL["a"]["grid"], 'LRATES="" LNREQ=300 RATES_a="14" NREQ=300').replace(" ARMS=", " BWA_FIXED=Y1 ARMS=")]
write("pack_lad_sm2.lst", sm2)
