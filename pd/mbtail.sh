#!/bin/bash
# mbtail.sh -- tail16 on all configs of the PD_PARAMS rule (v1.1), 2 reps
umask 077
cd ~/vpower/pd || exit 1
for rep in 1 2; do
  ./mb.sh mbt_a_B8_r$rep       "8,2048,2048,8,256:512:1024"  --nd 20 --tail 16
  ./mb.sh mbt_a_B16_r$rep      "16,2048,2048,8,256:512:1024" --nd 20 --tail 16
  ./mb.sh mbt_b_B16_r$rep      "16,512,512,8,128:256:512"    --nd 20 --tail 16
  ./mb.sh mbt_b_B20_r$rep      "20,512,512,8,128:256:512"    --nd 20 --tail 16
done
echo "$(date +%T) mbtail done" >> data/campaign.log
