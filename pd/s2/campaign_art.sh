#!/bin/bash
# campaign_art.sh <plan> -- campaign_pd.sh for art: same plan format, same server sharing / warm-up / resumability /
# pdguard.  Difference: in a batch job a PAUSE (guard trip or manual) must not hold the GPU, so the campaign stops the
# server and exits (exit code 3) instead of waiting.  Copy to run_*.frozen.sh before running.
source ~/vpower/pd/pdlib_art.sh
plan=$1
cur=""
while IFS="|" read -r -u 3 name model sargs bargs; do
  name=$(echo $name); model=$(echo $model)
  [ -z "$name" ] && continue
  case "$name" in \#*) continue;; esac
  if [ -f $DATA/$name.jsonl ] && tail -1 $DATA/$name.jsonl | grep -q footer; then continue; fi
  if [ -f $PD/PAUSE ]; then echo "$(date +%T) PAUSE present, stopping before $name" >> $DATA/campaign.log; srv_stop; exit 3; fi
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
