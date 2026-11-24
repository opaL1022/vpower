#!/bin/bash
#SBATCH --partition=8gpus
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --exclude=25a-hgpn010
#SBATCH --time=00:29:00
#SBATCH --no-requeue
# X3 (cont.): time FA3 decode build variants (x3_fa3k.py) vs stock; env TAGS="A B ..." (libs in $VP_DIR/fa3vp/lib)
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
cd "$VP_DIR" || exit 1
R=$(ls -d $HOME/q?ub/root); PY=$R/venv/sglang/bin/python3
OUT="$VP_DIR/x3k_${SLURM_JOB_ID}"; mkdir -p "$OUT/tmp"; chmod 700 "$OUT"
export PATH=$R/venv/sglang/bin:/usr/local/cuda/bin:$PATH CUDA_HOME=/usr/local/cuda TMPDIR="$OUT/tmp"
BIN=${X3BIN:-$VP_DIR/pd/x3bw2}
NODE=$(hostname)
echo "== node $NODE $(date -Is) bin $BIN"
G=${CUDA_VISIBLE_DEVICES:-0}
RS=$(nvidia-smi -i $G --query-gpu=clocks_event_reasons.active --format=csv,noheader | head -1)
nvidia-smi -i $G --query-gpu=name,temperature.gpu,power.draw,clocks.sm,clocks_event_reasons.active --format=csv,noheader
if [ $(( RS & 0x88 )) -ne 0 ]; then echo "HEALTH FAIL: clocks_event_reasons $RS has 0x8/0x80 -> exit 3"; exit 3; fi
H=$(timeout 120 $PY $VP_DIR/pd/health.py 2>/dev/null | head -1)
GM=$(echo "$H" | cut -d, -f5)
REF=$(awk -F, -v n="$NODE" '$2==n && $9==1 {print $7}' $VP_DIR/x3/node_health.csv | sort -n | head -1)
[ -z "$REF" ] && REF=1.394
echo "== health: $H  ref_ms $REF"
OK=$(awk -v g="$GM" -v r="$REF" 'BEGIN{ if (g=="" || g > r*1.05) print 0; else print 1 }')
echo "$(date +%F),$NODE,$G,$RS,,,${GM},$REF,$OK,$SLURM_JOB_ID" >> $OUT/node_health_row.csv
if [ "$OK" != 1 ]; then echo "HEALTH FAIL: GEMM $GM ms vs ref $REF (>5%) -> exit 3"; exit 3; fi
nvidia-smi -i $G --query-gpu=timestamp,clocks.sm,power.draw,temperature.gpu,clocks_event_reasons.active --format=csv -lms 1000 > $OUT/gpu.csv 2>&1 &
SMI=$!
export VP_GC_LIB=$VP_DIR/vp_gc.so
for t in stock ${TAGS:-A B C D E F G}; do
  L=stock; [ $t = stock ] || L=$VP_DIR/fa3vp/lib/vp_$t.so
  [ $t = stock ] || [ -f $L ] || { echo "   $t: no lib"; continue; }
  timeout 180 $PY $VP_DIR/pd/x3_fa3k.py --out $OUT --lib $L --tag $t > $OUT/k_$t.log 2>&1
  echo "   $t rc=$?"; grep -E "^\{|Error|error" $OUT/k_$t.log | cut -c1-200 | sed 's/^/     /'
done
$PY $VP_DIR/pd/x3_fa3k.py --out $OUT --compare > $OUT/compare.log 2>&1; cat $OUT/compare.log | sed 's/^/   /'
if [ -n "${NCU_TAGS:-}" ]; then
  FM=gpu__time_duration.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,dram__bytes_read.sum,launch__grid_size,launch__occupancy_limit_shared_mem,launch__occupancy_limit_registers,sm__warps_active.avg.pct_of_peak_sustained_active,launch__registers_per_thread
  for t in $NCU_TAGS; do
    L=stock; [ $t = stock ] || L=$VP_DIR/fa3vp/lib/vp_$t.so
    timeout 200 ncu --replay-mode application --nvtx --nvtx-include "x3k/" -k regex:"device_kernel" --clock-control none --metrics $FM --csv --page raw \
      --log-file $OUT/ncu_$t.csv $PY $VP_DIR/pd/x3_fa3k.py --out $OUT/ncu_run --lib $L --tag $t --ncu > $OUT/ncu_$t.stdout 2>&1
    echo "   ncu $t rc=$?"; grep -c device_kernel $OUT/ncu_$t.csv
  done
fi
kill $SMI 2>/dev/null
rm -rf $OUT/tmp $OUT/ncu_run
du -sh $OUT
echo "== done $(date -Is)"
