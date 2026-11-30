#!/bin/bash
# smoke.sh -- stage 2 first GPU job: build pdserver, quick llama-server + pdserver (selftest) runs, one overlap microbench.
cd ~/vpower/pd || exit 1
./build_pdserver_art.sh || exit 1
cp campaign_art.sh run_campaign_art.frozen.sh
./run_campaign_art.frozen.sh plan_s2smoke.txt
./mb_art.sh s2smoke_mb "8,2048,2048,4,256" --nd 32 --tail 16
PD_BENCH_KV=1 ./mb_art.sh s2smoke_mbkv "4,2048,2048,4,256" --nd 32 --tail 16
