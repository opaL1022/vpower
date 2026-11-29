#!/bin/bash
# mbsweep.sh -- submission-control microbench sweep (rule in PD_PARAMS.md section 1). 2 reps, interleaved.
umask 077
cd ~/vpower/pd || exit 1
for rep in 1 2; do
  for g in 0 1; do
    ./mb.sh mb_a_B8_g${g}_r$rep   "8,2048,2048,8,128:256:512:1024:2048,0,$g"  --nd 20 --slot-ctx 3072
    ./mb.sh mb_b_B16_g${g}_r$rep  "16,512,512,8,128:256:512,0,$g"             --nd 20 --slot-ctx 3072
    ./mb.sh mb_b_B20_g${g}_r$rep  "20,512,512,8,128:256:512,0,$g"             --nd 20 --slot-ctx 3072
  done
done
echo "$(date +%T) mbsweep done" >> data/campaign.log
