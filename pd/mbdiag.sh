#!/bin/bash
# mbdiag.sh -- isolate the per-prompt decode stall: which factor (decode B, decode ctx L0, prefill LP, last-token logits)
umask 077
cd ~/vpower/pd || exit 1
for rep in 1 2; do
  ./mb.sh mbd_B16_L512_LP2048_r$rep  "16,512,2048,8,512:1024"  --nd 20
  ./mb.sh mbd_B16_L2048_LP2048_r$rep "16,2048,2048,8,512:1024" --nd 20
  ./mb.sh mbd_B8_L512_LP512_r$rep    "8,512,512,8,128:256"     --nd 20
  ./mb.sh mbd_B8_L2048_LP512_r$rep   "8,2048,512,8,128:256"    --nd 20
  PD_DIAG_NOLOGITS=1 ./mb.sh mbd_B16_L512_LP512_nolog_r$rep "16,512,512,8,128:256:512" --nd 20
done
echo "$(date +%T) mbdiag done" >> data/campaign.log
