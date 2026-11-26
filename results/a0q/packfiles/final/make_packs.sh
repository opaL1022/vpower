#!/bin/bash
# make_packs.sh <fence knob for PD arms: I or J> -- round F (final rerun) pack files. PD default = _kE_kL_kV4096_kO + fence.
F=${1:-I}; cd "$(dirname "$0")"
C='HOOK=pyhook40 JSRV=jsrv39.job.sh VP_PD_ADAPT_T=5 TEXT=1 TEXTPOOL=1 VP_DG_SMS_TABLE=1 MAXRUN=256 MOECFG=/work/$USER/vp/moecfg_tuned NSOLO=64 KEEPTEXT=0 HWAIT=1500 SRV_TO=1720 BTO=900'
P="pdpriogo_p256_v3_kE_kL_k${F}_kV4096_kO_kX3_kC"; PE="pdpriogo_p256_v3_kE_kQ3_kL_k${F}_kV4096_kO_kX3_kC"
M=mixed4096_p256_v3; ME=mixed4096_p256_v3_kQ3
line() { echo "10|TAG=$1 $C $2 ARMS=\"$3\"|jsrvm2.job.sh"; }
# Poisson (a)(b)(c)(d), four arms
{ line fp 'WLS="a" LRATES="1 2.5 5 8" LNREQ=300 RATES_a="14 15 16 17 18" NREQ=1000' $M
  line fp 'WLS="a" LRATES="1 2.5 5 8" LNREQ=300 RATES_a="17 18 19 20 21" NREQ=1000' $ME
  line fp 'WLS="a" LRATES="1 2.5 5 8" LNREQ=300 RATES_a="11 12 13 14 15" NREQ=1000' $P
  line fp 'WLS="a" LRATES="1 2.5 5 8" LNREQ=300 RATES_a="14 16 18 20 22" NREQ=1000' $PE; } > pack_fpa.lst
{ line fp 'WLS="b" LRATES="2 5 9 14" LNREQ=300 RATES_b="22 24 26 28 30" NREQ=1000' $M
  line fp 'WLS="b" LRATES="2 5 9 14" LNREQ=300 RATES_b="26 28 30 32 34" NREQ=1000' $ME
  line fp 'WLS="b" LRATES="2 5 9 14" LNREQ=300 RATES_b="18 20 22 24 26" NREQ=1000' $P
  line fp 'WLS="b" LRATES="2 5 9 14" LNREQ=300 RATES_b="16 19 22 25 28" NREQ=1000' $PE; } > pack_fpb.lst
{ line fp 'WLS="c" LRATES="0.5 1 1.75" LNREQ=150 RATES_c="3.5 4 4.5 5" NREQ=400' $M
  line fp 'WLS="c" LRATES="0.5 1 1.75" LNREQ=150 RATES_c="4 4.5 5 5.5" NREQ=400' $ME
  line fp 'WLS="c" LRATES="0.5 1 1.75" LNREQ=150 RATES_c="3 3.5 4 4.5" NREQ=400' $P
  line fp 'WLS="c" LRATES="0.5 1 1.75" LNREQ=150 RATES_c="3.5 4 4.5 5" NREQ=400' $PE; } > pack_fpc.lst
{ line fp 'WLS="m" LRATES="1 2 3 4" LNREQ=300 RATES_m="5 6.5 8 9.5" NREQ=600' $M
  line fp 'WLS="m" LRATES="1 2 3 4" LNREQ=300 RATES_m="5 6.5 8 9.5" NREQ=600' $ME
  line fp 'WLS="m" LRATES="1 2 3 4" LNREQ=300 RATES_m="5 6.5 8 9.5" NREQ=600' $P
  line fp 'WLS="m" LRATES="1 2 3 4" LNREQ=300 RATES_m="5 6.5 8 9.5" NREQ=600' $PE; } > pack_fpd.lst
# gamma (a) and (d), four arms, one slot each
G="BURST=0.0625"
{ for a in $M $ME $P $PE; do line fg "$G "'WLS="a" LRATES="0.5 1" LNREQ=200 RATES_a="2 3 4" NREQ=350' $a; done; } > pack_fga.lst
{ for a in $M $ME $P $PE; do line fg "$G "'WLS="m" LRATES="0.25 0.5" LNREQ=150 RATES_m="1 2" NREQ=250' $a; done; } > pack_fgd.lst
# ngram (a)(b) and (c)
CK=chunk4096_p256_v3; CKN=chunk4096_p256_v3_kN8; PN="pdpriogo_p256_v3_kE_kN8_kL_k${F}_kV4096_kO_kX3_kC"
{ line fn 'WLS="a b" RATES_a="14 15 16 17 18" RATES_b="22 24 26 28 30" NREQ=1000' $CK
  line fn 'WLS="a b" RATES_a="12 14 16 18 20" RATES_b="20 24 28 32 36" NREQ=1000' $CKN
  line fn 'WLS="a b" RATES_a="11 12 13 14 15" RATES_b="18 20 22 24 26" NREQ=1000' $P
  line fn 'WLS="a b" RATES_a="9 11 13 15 17" RATES_b="16 19 22 25 28" NREQ=1000' $PN; } > pack_fnab.lst
{ line fn 'WLS="c" RATES_c="2.75 3 3.25 3.5" NREQ=500' $CK
  line fn 'WLS="c" RATES_c="2.5 3 3.5 4 4.5" NREQ=500' $CKN
  line fn 'WLS="c" RATES_c="3 3.25 3.5 3.75" NREQ=500' $P
  line fn 'WLS="c" RATES_c="2.5 3 3.5 4 4.5" NREQ=500' $PN; } > pack_fnc.lst
# (c) overlap A/B: the non-overlap loop has no chunk/short-first, so both arms run without them (pure overlap A/B)
{ line fo 'WLS="c" RATES_c="3 3.25 3.5 3.75" NREQ=500' pdpriog_p256_v3_kE
  line fo 'WLS="c" RATES_c="3 3.25 3.5 3.75" NREQ=500' "pdpriogo_p256_v3_kE_kL_k$F"; } > pack_foc.lst
# native PD + MPS with pd_prio_go and mixed4096, (a) and (c)
{ line fx 'WLS="a" LRATES="1 2.5 5 8" LNREQ=300 RATES_a="14 15 16 17 18" NREQ=1000' $M
  line fx 'WLS="a" LRATES="1 2.5 5 8" LNREQ=300 RATES_a="11 12 13 14 15" NREQ=1000' $P
  line fx 'WLS="a" LRATES="1 2.5 5 8" LNREQ=300 RATES_a="3.5 6.5 10 12" NREQ=600' npdmps50_p256_v3; } > pack_fxa.lst
{ line fx 'WLS="c" LRATES="0.5 1 1.75" LNREQ=150 RATES_c="2.25 2.75" NREQ=300' $M
  line fx 'WLS="c" LRATES="0.5 1 1.75" LNREQ=150 RATES_c="2.25 2.75" NREQ=300' $P
  line fx 'WLS="c" LRATES="0.5 1 1.75" LNREQ=150 RATES_c="2.25 2.75" NREQ=300' npdmps50_p256_v3; } > pack_fxc.lst
wc -l pack_f*.lst | tail -1
