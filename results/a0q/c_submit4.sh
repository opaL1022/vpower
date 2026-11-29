#!/bin/bash
# c_submit.sh -- round C submitter. queue file lines: "<group>|<pack file in packfiles/c1>|<gpus>|<description>".
# group "-": no node pin. Other groups: all jobs of the group must share a node. The group's first job is pinned to
# a node that is idle right now (sinfo -t idle) and the group's later jobs to the same node; a group named <x>2
# (pair) is only started when two queue slots are free, so both jobs are submitted back to back and start together.
# Keeps at most MAXJ (3) of my jobs in the queue (running + pending). No set -e (repo rule).
D=/home/<user>/Documents/vpower/results/a0q; Q=${1:-$D/c_queue.txt}; LOG=$D/submitted_pack.txt; P=$D/packfiles/final
MAXJ=${MAXJ:-3}; EX="25a-hgpn006,25a-hgpn007,25a-hgpn009,25a-hgpn010,25a-hgpn012,25a-hgpn[101-177]"
mkdir -p $D/nodes2
while [ -s $Q ]; do
  n=$(timeout 60 ssh -o BatchMode=yes nano4 'squeue -h -u $USER | wc -l' 2>/dev/null)
  [ -z "$n" ] && { sleep 60; continue; }
  line=$(head -1 $Q); IFS='|' read -r g pf ng desc <<< "$line"
  need=1; case $g in *2) [ -f $D/nodes2/$g ] || need=2;; esac
  if [ $((MAXJ - n)) -lt $need ]; then sleep 60; continue; fi
  pin=""
  if [ "$g" != "-" ]; then
    if [ ! -f $D/nodes2/$g ]; then
      idle=$(timeout 60 ssh -o BatchMode=yes nano4 'sinfo -h -p 8gpus -t idle -o %n' 2>/dev/null | grep -v -E 'hgpn0(06|07|10|12)$|hgpn1[0-7][0-9]$' | sort | head -1)
      [ -z "$idle" ] && { sleep 60; continue; }
      echo $idle > $D/nodes2/$g
    fi
    pin="-w $(cat $D/nodes2/$g)"
  fi
  scp -O -q $P/$pf nano4:/work/<user>/vp/packs/$pf || { sleep 60; continue; }
  out=$(timeout 60 ssh -o BatchMode=yes nano4 "cd /work/\$USER/vp; REF_MS=1.40 sbatch -J pk --gres=gpu:$ng --cpus-per-task=$((10 * ng)) --mem=$((80 * ng))G --exclude=$EX $pin -o /work/\$USER/vp/pk_%j.out pack5.job.sh packs/$pf" 2>&1)
  if echo "$out" | grep -q "Submitted batch job"; then
    j=$(echo $out | awk '{print $4}')
    tail -n +2 $Q > $Q.new && mv $Q.new $Q
    echo "$(date +%T) $j pack=$pf gpus=$ng ${pin:+node=${pin#-w }} group=$g :: $desc" >> $LOG
    sleep 5; continue
  else
    # sbatch printed nothing / an error: check whether it was submitted anyway before trying again
    sleep 20
    j=$(timeout 60 ssh -o BatchMode=yes nano4 "for i in \$(squeue -h -u \$USER -o %i); do scontrol show job \$i | grep -q 'packs/$pf' && echo \$i; done; sacct -X -n -u \$USER -S now-1hours -o JobID,SubmitLine%200 | grep 'packs/$pf' | awk '{print \$1}'" 2>/dev/null | sort -u | tail -1)
    if [ -n "$j" ]; then
      tail -n +2 $Q > $Q.new && mv $Q.new $Q
      echo "$(date +%T) $j pack=$pf gpus=$ng ${pin:+node=${pin#-w }} group=$g :: $desc (sbatch printed nothing; job found by squeue/sacct)" >> $LOG
    else
      echo "$(date +%T) FAIL $pf (not in squeue/sacct) $out" >> $LOG; sleep 120
    fi
  fi
done
echo "$(date +%T) c_submit: queue empty" >> $LOG
