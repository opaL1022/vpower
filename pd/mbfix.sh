#!/bin/bash
# mbfix.sh -- candidate fixes for the per-prompt decode stall: HSA_ENABLE_SDMA=0, --tail 16/32
umask 077
cd ~/vpower/pd || exit 1
for rep in 1 2; do
  HSA_ENABLE_SDMA=0 ./mb.sh mbf_sdma0_B16_L512_LP512_r$rep  "16,512,512,8,128:256:512" --nd 20
  HSA_ENABLE_SDMA=0 ./mb.sh mbf_sdma0_B20_L512_LP512_r$rep  "20,512,512,8,256:512"     --nd 20
  HSA_ENABLE_SDMA=0 ./mb.sh mbf_sdma0_B8_L2048_LP2048_r$rep "8,2048,2048,8,512:1024:2048" --nd 20
  ./mb.sh mbf_tail16_B16_L512_LP512_r$rep "16,512,512,8,256:512" --nd 20 --tail 16
  ./mb.sh mbf_tail16_B20_L512_LP512_r$rep "20,512,512,8,256:512" --nd 20 --tail 16
done
echo "$(date +%T) mbfix done" >> data/campaign.log
