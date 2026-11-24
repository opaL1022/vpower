#!/bin/bash
# saturation probe: Qwen2.5-3B, np16 b2048 ub512 fa on, open loop n=60 per rate
source ~/vpower/pd/pdlib.sh
C="-c 65536 -kvu -np 16 -b 2048 -ub 512 -fa on"
srv_start sat0_a q3b $C || exit 1
warm fixed:2048:256 4 8
for r in 0.3 0.45 0.6 0.75; do
  mon_start $DATA/sat0_a_r$r.mon
  bench --wl fixed:2048:256 --mode open --rate $r --n 60 --out $DATA/sat0_a_r$r.jsonl
  mon_stop
done
for r in 0.6 1.0 1.4 1.8; do
  mon_start $DATA/sat0_b_r$r.mon
  bench --wl fixed:512:512 --mode open --rate $r --n 60 --out $DATA/sat0_b_r$r.jsonl
  mon_stop
done
srv_stop
echo "$(date +%T) sat0 done" >> $DATA/campaign.log
