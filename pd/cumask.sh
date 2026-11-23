#!/bin/bash
# cumask.sh -- two llama-server processes on one GPU, CU-partitioned with HSA_CU_MASK (prefill server P / decode
# server D).  D runs a decode-only load (8 concurrent streams, 512-token prompts, 1536 output tokens, started at
# t=0); P gets a stream of 2048-token prefill-only requests (n_predict=1, closed loop, 1 at a time) starting
# ~12 s later.  ITL of D is then split into "P idle" vs "P busy" windows by pdcumask.py.
# usage: cumask.sh <tag> <P mask|none> <D mask|none> [rep]
source ~/vpower/pd/pdlib.sh
tag=$1; pm=$2; dm=$3; rep=${4:-1}
name=cm_${tag}_r$rep
penv=""; denv=""
[ "$pm" != none ] && penv="HSA_CU_MASK=$pm"
[ "$dm" != none ] && denv="HSA_CU_MASK=$dm"
SP_D=""
stop_all() { [ -n "$SP_D" ] && kill $SP_D 2>/dev/null; wait $SP_D 2>/dev/null; SP_D=""; srv_stop; }
trap 'stop_all; cleanup' EXIT
# decode server on 8091
PORT=8091 SRV_ENV="$denv" srv_start ${name}_D q3b -c 16896 -np 8 -b 512 -ub 512 -fa on || exit 1
SP_D=$SP; SP=""
PORT=8090 SRV_ENV="$penv" srv_start ${name}_P q3b -c 4160 -np 1 -b 2048 -ub 512 -fa on || exit 1
PORT=8091 warm fixed:512:32 8 8
PORT=8090 warm fixed:2048:1 1 2
mon_start $DATA/$name.mon
PORT=8091 bench --wl fixed:512:1536 --mode burst --conc 8 --n 8 --seed 11 --out $DATA/${name}_D.jsonl &
BD=$!
sleep 12
PORT=8090 bench --wl fixed:2048:1 --mode closed --conc 1 --n 10 --seed 12 --out $DATA/${name}_P.jsonl
wait $BD
mon_stop
echo "$(date +%T) $name done (P=$pm D=$dm)" >> $DATA/campaign.log
