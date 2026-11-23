#!/bin/bash
# feeds queue.txt lines (one sbatch command each, run in /work/$USER/vp on nano4) while my job count < LIMIT
Q=/home/<user>/Documents/vpower/results/a0q/queue.txt; LOG=/home/<user>/Documents/vpower/results/a0q/submitted.txt; LIMIT=${LIMIT:-9}
while [ -s $Q ]; do
  n=$(ssh nano4 'squeue -h -u $USER | wc -l' 2>/dev/null) || { sleep 60; continue; }
  if [ "$n" -lt "$LIMIT" ]; then
    line=$(head -1 $Q)
    if [ "${line%% *}" = GATE ]; then
      g=/home/<user>/Documents/vpower/results/a0q/gate_${line#GATE }
      [ -e $g ] || { sleep 30; continue; }
      echo "$(date +%T) gate ${line#GATE } open" >> $LOG; sed -i 1d $Q; continue
    fi
    if [ "${line%% *}" = WAIT ]; then
      nm=${line#WAIT }
      if ssh nano4 "squeue -h -u \$USER -n $nm" 2>/dev/null | grep -q .; then sleep 60; continue; fi
      echo "$(date +%T) barrier $nm passed" >> $LOG; sed -i 1d $Q; continue
    fi
    out=$(ssh nano4 "cd /work/\$USER/vp; $line" 2>&1)
    if echo "$out" | grep -q "Submitted batch job"; then
      echo "$(date +%T) $(echo $out | awk '{print $4}') $line" >> $LOG; sed -i 1d $Q
    else
      echo "$(date +%T) FAIL $out" >> $LOG
      if echo "$out" | grep -q "timed out"; then
        # sbatch may have succeeded despite the timeout: look for a job with this -J submitted in the last 3 min
        jn=$(echo "$line" | sed -n 's/.*-J \([^ ]*\).*/\1/p')
        sleep 30
        hit=$(ssh nano4 "squeue -h -u \$USER -n $jn -o '%i %V'" 2>/dev/null | while read id t; do
                [ $(( $(date +%s) - $(date -d "$t" +%s) )) -lt 180 ] && echo $id; done | tail -1)
        if [ -n "$hit" ]; then echo "$(date +%T) $hit (recovered after timeout) $line" >> $LOG; sed -i 1d $Q; continue; fi
      fi
      sleep 60
    fi
  else
    sleep 60
  fi
done
echo "queue empty $(date +%T)" >> $LOG
