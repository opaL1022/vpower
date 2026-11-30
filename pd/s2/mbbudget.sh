#!/bin/bash
# mbbudget.sh -- PD_PARAMS_s2 section 1 budget sweep (pu 128/256 x budget 128/256/512, gate 0, tail 16), 2 reps interleaved
umask 077
cd ~/vpower/pd || exit 1
export PD_BENCH_THR=35.3
for rep in 1 2; do
  for bud in 128 256 512; do
    ./mb_art.sh s2mbU_a_B8_u${bud}_r$rep  "8,2048,2048,8,128:256,$bud,0" --nd 20 --slot-ctx 3072 --tail 16
    ./mb_art.sh s2mbU_b_B16_u${bud}_r$rep "16,512,512,8,128:256,$bud,0"  --nd 20 --slot-ctx 3072 --tail 16
    ./mb_art.sh s2mbU_b_B20_u${bud}_r$rep "20,512,512,8,128:256,$bud,0"  --nd 20 --slot-ctx 3072 --tail 16
  done
done
echo "$(date +%T) mbbudget done" >> data/campaign.log
