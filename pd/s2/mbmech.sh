#!/bin/bash
# mbmech.sh -- stage 2 mechanism microbench (pdserver --bench), 2 reps interleaved (rep outer). Run inside job.sh.
#  C  prefill slowdown vs decode batch: mini's exact config (ctx 2048, LP 2048, tail 16), pu 256 (frozen on mini) + 512/1024
#  A  "prefill unit with output blocks decode": (b)-type ctx 512 / LP 512 and (a)-type 2048/2048; tail 0 vs tail 16 vs
#     no-logits diagnostic (tail 0), decode B = 8/16/32
#  K  KV get (state_seq_get_data) alone vs while decode runs, LP 512 / 2048
#  R  PD_PARAMS section 1 sweep (tail 16 fixed, v1.1): (a) B8 ctx2048 LP2048, (b) B16/B20 ctx512 LP512, pu x gate
umask 077
cd ~/vpower/pd || exit 1
export PD_BENCH_THR=${PD_BENCH_THR:-35.5}   # 5 x T_iter estimate from the smoke solo (ITL 7.1 ms); counter only
for rep in 1 2; do
  for B in 1 2 4 8 16 32; do
    ./mb_art.sh s2mbC_B${B}_r$rep "$B,2048,2048,8,256:512:1024" --nd 32 --tail 16
  done
  for B in 8 16 32; do
    ./mb_art.sh s2mbA_b_t0_B${B}_r$rep  "$B,512,512,8,128:256:512" --nd 32 --tail 0
    ./mb_art.sh s2mbA_b_t16_B${B}_r$rep "$B,512,512,8,128:256:512" --nd 32 --tail 16
    PD_DIAG_NOLOGITS=1 ./mb_art.sh s2mbA_b_nolog_B${B}_r$rep "$B,512,512,8,128:256:512" --nd 32 --tail 0
  done
  ./mb_art.sh s2mbA_a_t0_B16_r$rep  "16,2048,2048,8,256:512:2048" --nd 32 --tail 0
  ./mb_art.sh s2mbA_a_t16_B16_r$rep "16,2048,2048,8,256:512:2048" --nd 32 --tail 16
  for B in 1 16; do
    PD_BENCH_KV=1 ./mb_art.sh s2mbK_LP512_B${B}_r$rep  "$B,512,512,8,256"   --nd 32 --tail 16
    PD_BENCH_KV=1 ./mb_art.sh s2mbK_LP2048_B${B}_r$rep "$B,2048,2048,8,256" --nd 32 --tail 16
  done
  for g in 0 1; do
    ./mb_art.sh s2mbR_a_B8_g${g}_r$rep  "8,2048,2048,8,128:256:512:1024:2048,0,$g" --nd 20 --slot-ctx 3072 --tail 16
    ./mb_art.sh s2mbR_b_B16_g${g}_r$rep "16,512,512,8,128:256:512,0,$g"            --nd 20 --slot-ctx 3072 --tail 16
    ./mb_art.sh s2mbR_b_B20_g${g}_r$rep "20,512,512,8,128:256:512,0,$g"            --nd 20 --slot-ctx 3072 --tail 16
  done
done
echo "$(date +%T) mbmech done" >> data/campaign.log
