#!/bin/bash
# campaign.sh <plan> -- run a plan file of open/closed-loop arms against llama-server on mini.
# plan line:  name | model-key | server args | pdbench args      ('#' = comment)
# Consecutive lines with the same (model, server args) share one server start (+ warm-up).
# Between lines: if ~/vpower/pd/PAUSE exists, wait (touch PAUSED) until it is removed.
# Already-finished arms (data/<name>.jsonl with a footer line) are skipped, so a plan can be resumed.
# Copy to a frozen file before running (cp campaign.sh run_x.frozen.sh) -- never edit a running script.
source ~/vpower/pd/pdlib.sh
plan=$1
cur=""
while IFS="|" read -r -u 3 name model sargs bargs; do
  name=$(echo $name); model=$(echo $model)
  [ -z "$name" ] && continue
  case "$name" in \#*) continue;; esac
  if [ -f $DATA/$name.jsonl ] && tail -1 $DATA/$name.jsonl | grep -q footer; then continue; fi
  while [ -f $PD/PAUSE ]; do touch $PD/PAUSED; sleep 5; done; rm -f $PD/PAUSED
  key="$model|$sargs"
  if [ "$key" != "$cur" ]; then
    srv_stop
    srv_start srv_$name $model $sargs || { echo "$(date +%T) FAIL start $name" >> $DATA/campaign.log; cur=""; continue; }
    wl=$(echo "$bargs" | sed -n 's/.*--wl \([^ ]*\).*/\1/p')
    warm $wl 4 8
    cur=$key
  fi
  echo "$(date +%T) RUN $name: $bargs" >> $DATA/campaign.log
  mon_start $DATA/$name.mon
  bench $bargs --tag $(echo $name | sed -n 's/.*_\(rep[0-9]*\)$/\1/p') --out $DATA/$name.jsonl < /dev/null
  mon_stop
  # per-arm one-line summary for the log (descriptive only)
  python3 $PD/pdsum.py --trim 0.1 $DATA/$name.jsonl >> $DATA/campaign.sum
done 3< $plan
srv_stop
echo "$(date +%T) plan $plan done" >> $DATA/campaign.log
