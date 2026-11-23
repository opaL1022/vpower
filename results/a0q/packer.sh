#!/bin/bash
# Packed submitter. queue_pack.txt lines: "<group>|<cpus>|<memGB>|<env assignments>|<script>".
# While my job count < 4 (QOS MaxJobsPU=4): take the first line's class (serving: its TAG, e.g. a0a2 = same workload &
# rep, so compared arms share a node; everything else: class "mb"), collect up to 4 lines of that class in queue order,
# write the pack file to nano4 and submit pack4.job.sh with gres=gpu:N, cpus=sum, mem=sum, excluding unhealthy nodes
# (results/node_health.csv rows with ok=0) and 25a-hgpn010. Re-queues arms that a pack rejected (packs/requeue_*.txt)
# and appends HEALTH lines of finished packs to node_health.csv.
D=/home/<user>/Documents/vpower/results/a0q; Q=$D/queue_pack.txt; LOG=$D/submitted_pack.txt
NH=/home/<user>/Documents/vpower/results/node_health.csv
[ -f $NH ] || echo "date,node,gpu,reasons,temp_C,power_W,gemm_ms,ref_ms,ok,job" > $NH
n_pack=$(ls $D/packfiles 2>/dev/null | wc -l); mkdir -p $D/packfiles
seen_jobs=" $(awk -F, "NR>1{print \$10}" $NH 2>/dev/null | sort -u | tr "\n" " ") "
harvest() {
  # health lines + requeue files of packs that have written them
  for j in $(grep -oE "^[0-9:]+ [0-9]+" $LOG 2>/dev/null | awk '{print $2}'); do
    case "$seen_jobs" in *" $j "*) continue;; esac
    out=$(ssh nano4 "grep -h '^   HEALTH' /work/\$USER/vp/pk_$j.out 2>/dev/null; cat /work/\$USER/vp/packs/requeue_$j.txt 2>/dev/null | sed 's/^/REQ /'" 2>/dev/null)
    [ -z "$out" ] && continue
    echo "$out" | grep "HEALTH" | while read -r _ node gpu rs t p g r ok; do
      echo "$(date +%F),$node,${gpu#gpu},${rs#reasons=},${t#temp=},${p#power=},${g#gemm_ms=},${r#ref=},${ok#ok=},$j" >> $NH
    done
    echo "$out" | grep "^REQ " | sed 's/^REQ /requeue|/' | while IFS='|' read -r _ c e s; do
      m=64; [ "$s" != a0srv.job.sh ] && m=96; case "$e" in *NCUWRAP*) m=160;; esac; echo "requeue|$c|$m|$e|$s"; done > $D/req_$j.tmp
    if [ -s $D/req_$j.tmp ]; then cat $D/req_$j.tmp $Q > $Q.new && mv $Q.new $Q; echo "$(date +%T) requeued $(wc -l < $D/req_$j.tmp) arms from $j" >> $LOG; fi
    rm -f $D/req_$j.tmp
    seen_jobs="$seen_jobs$j "
  done
}
while true; do
  harvest
  [ -s $Q ] || { echo "queue empty $(date +%T)" >> $LOG; break; }
  n=$(ssh nano4 'squeue -h -u $USER | wc -l' 2>/dev/null) || { sleep 60; continue; }
  if [ "$n" -ge 4 ]; then sleep 60; continue; fi
  first=$(head -1 $Q); g=${first%%|*}; script=${first##*|}
  cls=$g; [ "$script" != a0srv.job.sh ] && cls=mb
  python3 - "$Q" "$cls" > $D/pick.tmp <<'EOF'
import sys
q, cls = sys.argv[1], sys.argv[2]
L = [l for l in open(q).read().splitlines() if l.strip()]
def c(l):
    g = l.split('|')[0]; s = l.split('|')[-1]
    return g if s == 'a0srv.job.sh' else 'mb'
pick, rest = [], []
for l in L:
    if len(pick) < 4 and c(l) == cls: pick.append(l)
    else: rest.append(l)
open(q + '.rest', 'w').write("\n".join(rest) + ("\n" if rest else ""))
print("\n".join(pick))
EOF
  np=$(wc -l < $D/pick.tmp); [ "$np" -ge 1 ] || { sleep 60; continue; }
  cpus=$(awk -F'|' '{s+=$2} END{print s}' $D/pick.tmp); mem=$(awk -F'|' '{s+=$3} END{print s}' $D/pick.tmp)
  n_pack=$((n_pack + 1)); pf=pack_$(date +%m%d%H%M%S)_$n_pack.lst
  cut -d'|' -f2,4,5 $D/pick.tmp > $D/packfiles/$pf
  bad=$(awk -F, 'NR>1 && $9=="0" {print $2}' $NH | sort -u | tr '\n' ',' ); ex="25a-hgpn010,${bad%,}"; ex=${ex%,}
  ssh nano4 "mkdir -p /work/\$USER/vp/packs; cat > /work/\$USER/vp/packs/$pf" < $D/packfiles/$pf
  out=$(ssh nano4 "cd /work/\$USER/vp; REF_MS=1.40 sbatch -J pk --gres=gpu:$np --cpus-per-task=$cpus --mem=${mem}G --exclude=$ex -o /work/\$USER/vp/pk_%j.out pack4.job.sh packs/$pf" 2>&1)
  if echo "$out" | grep -q "Submitted batch job"; then
    j=$(echo $out | awk '{print $4}'); mv $Q.rest $Q
    echo "$(date +%T) $j pack=$pf gpus=$np cpus=$cpus mem=${mem}G exclude=$ex :: $(cut -d'|' -f4 $D/pick.tmp | cut -c1-60 | tr '\n' ';')" >> $LOG
  else
    echo "$(date +%T) FAIL $out" >> $LOG; rm -f $Q.rest; sleep 60
  fi
done
