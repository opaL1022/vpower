#!/bin/bash
# mbbudget2.sh -- controlled budget sweep (PD_PARAMS_s2 section 1 amendment): pu 256, budget 0/128/256/512, 3 reps interleaved
umask 077
cd ~/vpower/pd || exit 1
export PD_BENCH_THR=35.3
for rep in 1 2 3; do
  for bud in 0 128 256 512; do
    ./mb_art.sh s2mbV_a_B8_u${bud}_r$rep  "8,2048,2048,8,256,$bud,0" --nd 20 --slot-ctx 3072 --tail 16
    ./mb_art.sh s2mbV_b_B16_u${bud}_r$rep "16,512,512,8,256,$bud,0"  --nd 20 --slot-ctx 3072 --tail 16
    ./mb_art.sh s2mbV_b_B20_u${bud}_r$rep "20,512,512,8,256,$bud,0"  --nd 20 --slot-ctx 3072 --tail 16
  done
done
echo "$(date +%T) mbbudget2 done" >> data/campaign.log
