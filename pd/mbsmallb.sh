#!/bin/bash
# mbsmallb.sh -- prefill slowdown vs decode batch size (pu 256 tail16 frozen, and 512/1024 for reference), 2 reps
umask 077
cd ~/vpower/pd || exit 1
for rep in 1 2; do
  for B in 1 2 4; do
    ./mb.sh mbs_B${B}_r$rep "$B,2048,2048,8,256:512:1024" --nd 20 --tail 16
  done
done
echo "$(date +%T) mbsmallb done" >> data/campaign.log
