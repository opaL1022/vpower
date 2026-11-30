#!/usr/bin/env python3
"""mkcor_s2.py -- stage-2 correctness plan (same comparisons as stage 1 plan_cor*.txt), PD args from mkplan_s2.py constants."""
import importlib.util, os, sys
spec = importlib.util.spec_from_file_location("mk", os.path.join(os.path.dirname(os.path.abspath(__file__)), "mkplan_s2.py"))
sys.argv = ["mkplan_s2.py", "none"]
mk = importlib.util.module_from_spec(spec); spec.loader.exec_module(mk)
PDF = "@pd --slot-ctx {slot} " + mk.pd_common()
def pd(slot, pu=None, tail=None):
    s = PDF.format(slot=slot)
    if pu is not None: s = s.replace(f"--pu {mk.PU}", f"--pu {pu}")
    if tail is not None: s = s.replace(f"--tail {mk.TAIL}", f"--tail {tail}")
    return s
B = "--wl fixed:512:512 --seed 1 --save_tokens"
A = "--wl fixed:2048:256 --seed 1 --save_tokens"
D = "--wl mix:512:4096:0.2:256 --seed 1 --save_tokens"
L = [
 ("s2cor_b_ls512_solo_rep1", "-c 98304 -np 32 -b 512 -ub 512 -fa on -cb", f"{B} --mode closed --conc 1 --n 16"),
 ("s2cor_b_ls512u256_solo_rep1", "-c 98304 -np 32 -b 512 -ub 256 -fa on -cb", f"{B} --mode closed --conc 1 --n 16"),
 ("s2cor_b_ls256_solo_rep1", "-c 98304 -np 32 -b 256 -ub 256 -fa on -cb", f"{B} --mode closed --conc 1 --n 16"),
 ("s2cor_b_ls1024_solo_rep1", "-c 98304 -np 32 -b 1024 -ub 1024 -fa on -cb", f"{B} --mode closed --conc 1 --n 16"),
 ("s2cor_b_ls1024_load_rep1", "-c 98304 -np 32 -b 1024 -ub 1024 -fa on -cb", f"{B} --mode open --rate 2.0 --n 60"),
 ("s2cor_b_pdpu512t0_solo_rep1", pd(3072, 512, 0), f"{B} --mode closed --conc 1 --n 16"),
 ("s2cor_b_pdpu256t0_solo_rep1", pd(3072, 256, 0), f"{B} --mode closed --conc 1 --n 16"),
 ("s2cor_b_pd_solo_rep1", pd(3072), f"{B} --mode closed --conc 1 --n 16"),
 ("s2cor_b_pd_load_rep1", pd(3072), f"{B} --mode open --rate 2.0 --n 60"),
 ("s2cor_a_ls2048_solo_rep1", "-c 49152 -np 16 -b 2048 -ub 2048 -fa on -cb", f"{A} --mode closed --conc 1 --n 8"),
 ("s2cor_a_ls2048_load_rep1", "-c 49152 -np 16 -b 2048 -ub 2048 -fa on -cb", f"{A} --mode open --rate 1.2 --n 40"),
 ("s2cor_a_ls256_solo_rep1", "-c 49152 -np 16 -b 2048 -ub 256 -fa on -cb", f"{A} --mode closed --conc 1 --n 8"),
 ("s2cor_a_pd_solo_rep1", pd(3072), f"{A} --mode closed --conc 1 --n 8"),
 ("s2cor_a_pd_load_rep1", pd(3072), f"{A} --mode open --rate 1.0 --n 40"),
 ("s2cor_d_ls_solo_rep1", "-c 73728 -np 16 -b 2048 -ub 256 -fa on -cb", f"{D} --mode closed --conc 1 --n 12"),
 ("s2cor_d_pd_solo_rep1", pd(4608), f"{D} --mode closed --conc 1 --n 12"),
 ("s2cor_d_pd_load_rep1", pd(4608), f"{D} --mode open --rate 1.2 --n 60"),
]
for n, s, b in L:
    print(f"{n} | q3b | {s} | {b}")
