#!/bin/bash
#SBATCH --partition=8gpus
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --time=00:29:00
#SBATCH --no-requeue
# Packed job: up to 4 independent single-GPU arms, one per GPU (gres / cpus / mem are given by the submitter).
# usage: sbatch --gres=gpu:N --cpus-per-task=C --mem=M pack4.job.sh <pack file>
#   pack file: one line per arm: "<cpus>|<env assignments>|<script>"  (script = a0srv.job.sh / pq0.job.sh / ...)
# Health check first (packs/health_<job>.csv; health2.py adds a 60 s sustained GEMM: SM clock median < MIN_LOAD_MHZ=1850 -> unhealthy): a GPU whose idle clocks_event_reasons has 0x8/0x80 or whose fixed GEMM
# (bf16 8192^3, median of 10) is >5% slower than REF_MS (or the fastest GPU of this job) is not used; its arm line goes
# to packs/requeue_<job>.txt for the submitter. Each arm: CUDA_VISIBLE_DEVICES=<i>, SUBID=_g<i>, taskset to its own
# contiguous slice of the job's CPUs, output pk_<job>_g<i>.out.
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
cd "$VP_DIR" || exit 1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
PACK=$1
R=$(ls -d $HOME/q?ub/root); PY=$R/venv/sglang/bin/python3
mkdir -p $VP_DIR/packs
echo "== pack node $(hostname) $(date -Is) job $SLURM_JOB_ID pack $PACK"
cat $PACK | cut -c1-200 | sed 's/^/   arm: /'
$PY $VP_DIR/pd/health2.py > $VP_DIR/packs/health_$SLURM_JOB_ID.csv 2> $VP_DIR/packs/health_$SLURM_JOB_ID.err
NG=$(wc -l < $VP_DIR/packs/health_$SLURM_JOB_ID.csv)
REF=$(awk -F, -v r="${REF_MS:-}" 'BEGIN{m=1e9} {if ($5 < m) m=$5} END{if (r != "" && r < m) m=r; print m}' $VP_DIR/packs/health_$SLURM_JOB_ID.csv)
declare -a OK
while IFS=, read -r i rs t p g lm lr; do
  bad=0
  [ "${lm:-0}" -lt "${MIN_LOAD_MHZ:-0}" ] && bad=1   # record-only: a 60 s GEMM burn power-caps every node (~1,440-1,470 MHz), see MEASURE
  [ $(( rs & 0x88 )) -ne 0 ] && bad=1
  awk -v g="$g" -v r="$REF" 'BEGIN{exit !(g > 1.05 * r)}' && bad=1
  OK[$i]=$((1 - bad))
  echo "   HEALTH $(hostname) gpu$i reasons=$rs temp=$t power=$p gemm_ms=$g ref=$REF load_mhz=$lm load_reasons=$lr ok=$((1 - bad))"
done < $VP_DIR/packs/health_$SLURM_JOB_ID.csv
CPUS=($(taskset -cp $$ | sed 's/.*: //' | $PY -c "
import sys
s=[]
for p in sys.stdin.read().strip().split(','):
    a,_,b=p.partition('-'); s+=list(range(int(a),int(b or a)+1))
print(' '.join(map(str,s)))"))
i=0; c0=0; pids=()
while IFS='|' read -r ncpu envp script; do
  [ -z "$script" ] && continue
  slice=$(echo "${CPUS[@]:$c0:$ncpu}" | tr ' ' ','); c0=$((c0 + ncpu))
  if [ "${OK[$i]:-0}" != 1 ]; then
    echo "   gpu$i unhealthy or missing -> requeue: $(echo $envp | cut -c1-80)"
    echo "$ncpu|$envp|$script" >> $VP_DIR/packs/requeue_$SLURM_JOB_ID.txt
  else
    echo "   gpu$i cpus $slice : $(echo $envp | cut -c1-100) $script"
    ( export SUBID=_g$i CUDA_VISIBLE_DEVICES=$i
      exec taskset -c $slice bash -c "$envp bash $VP_DIR/$script" ) > $VP_DIR/pk_${SLURM_JOB_ID}_g$i.out 2>&1 &
    pids+=($!)
  fi
  i=$((i + 1))
done < $PACK
for p in "${pids[@]}"; do wait $p; done
echo "== pack done $(date -Is)"
