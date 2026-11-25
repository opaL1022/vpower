#!/bin/bash
# c_submit.sh -- round C submitter. queue file lines: "<group>|<pack file in packfiles/c1>|<gpus>|<description>".
# Keeps at most MAXJ (3) of my jobs in the queue (running + pending). The first job of a group runs where Slurm puts
# it; its node is recorded in nodes/<group> and later jobs of the group are pinned there (-w), so every comparison
# of a scenario is on one node. Logs to submitted_pack.txt. No set -e (see repo rules).
D=/home/<user>/Documents/vpower/results/a0q; Q=${1:-$D/c_queue.txt}; LOG=$D/submitted_pack.txt; P=$D/packfiles/c1
MAXJ=${MAXJ:-3}; EX="25a-hgpn007,25a-hgpn010,25a-hgpn012,25a-hgpn[101-177]"
mkdir -p $D/nodes
while [ -s $Q ]; do
  n=$(timeout 60 ssh -o BatchMode=yes nano4 'squeue -h -u $USER | wc -l' 2>/dev/null)
  [ -z "$n" ] && { sleep 60; continue; }
  # pinned groups: wait until the group's first job has a node
  line=$(head -1 $Q); IFS='|' read -r g pf ng desc <<< "$line"
  pin=""
  if [ -f $D/nodes/$g ]; then
    node=$(cat $D/nodes/$g)
    if [ "${node#job:}" != "$node" ]; then   # first job still pending: resolve its node
      j0=${node#job:}; nn=$(timeout 60 ssh -o BatchMode=yes nano4 "squeue -h -j $j0 -o %N; sacct -X -n -j $j0 -o NodeList" 2>/dev/null | grep -o '25a-hgpn[0-9]*' | head -1)
      [ -z "$nn" ] && { sleep 60; continue; }
      echo $nn > $D/nodes/$g; node=$nn
    fi
    pin="-w $node"
  fi
  if [ "$n" -ge $MAXJ ]; then sleep 60; continue; fi
  scp -O -q $P/$pf nano4:/work/<user>/vp/packs/$pf || { sleep 60; continue; }
  out=$(timeout 60 ssh -o BatchMode=yes nano4 "cd /work/\$USER/vp; REF_MS=1.40 sbatch -J pk --gres=gpu:$ng --cpus-per-task=$((10 * ng)) --mem=$((80 * ng))G --exclude=$EX $pin -o /work/\$USER/vp/pk_%j.out pack5.job.sh packs/$pf" 2>&1)
  if echo "$out" | grep -q "Submitted batch job"; then
    j=$(echo $out | awk '{print $4}')
    [ -f $D/nodes/$g ] || echo "job:$j" > $D/nodes/$g
    tail -n +2 $Q > $Q.new && mv $Q.new $Q
    echo "$(date +%T) $j pack=$pf gpus=$ng ${pin:+node=${pin#-w }} group=$g :: $desc" >> $LOG
  else
    echo "$(date +%T) FAIL $pf $out" >> $LOG; sleep 120
  fi
  sleep 20
done
echo "$(date +%T) c_submit: queue empty" >> $LOG
