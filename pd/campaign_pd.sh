#!/bin/bash
# campaign_pd.sh <plan> -- campaign.sh, plus: server args starting with "@pd" start pdserver (rest = pdserver args).
# plan line:  name | model-key | server args | pdbench args      ('#' = comment)
# Consecutive lines with the same (model, server args) share one server start (+ warm-up).  PAUSE file pauses between
# lines; finished arms (footer present) are skipped (resumable).  Copy to run_*.frozen.sh before running.
source ~/vpower/pd/pdlib_pd.sh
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
    sa=$(echo $sargs); srvname=srv_$name
    case "$sa" in
      @pd*) srv_start_pd srv_$name $model ${sa#@pd} || { echo "$(date +%T) FAIL start $name" >> $DATA/campaign.log; cur=""; continue; } ;;
      *)    srv_start srv_$name $model $sa || { echo "$(date +%T) FAIL start $name" >> $DATA/campaign.log; cur=""; continue; } ;;
    esac
    wl=$(echo "$bargs" | sed -n 's/.*--wl \([^ ]*\).*/\1/p')
    warm $wl 4 8
    cur=$key
  fi
  echo "$(date +%T) RUN $name: $bargs" >> $DATA/campaign.log
  mon_start $DATA/$name.mon
  bench $bargs --tag $(echo $name | sed -n 's/.*_\(rep[0-9]*\)$/\1/p') --out $DATA/$name.jsonl < /dev/null
  mon_stop
  python3 $PD/pdsum.py --trim 0.1 $DATA/$name.jsonl >> $DATA/campaign.sum
  $PD/pdguard.sh $name $DATA/srv_$srvname.log
done 3< $plan
srv_stop
echo "$(date +%T) plan $plan done" >> $DATA/campaign.log
