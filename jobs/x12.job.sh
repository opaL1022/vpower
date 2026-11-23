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
# X1 (HBM read bandwidth vs SM count, LDG vs TMA bulk; x1bw) and X2 (L2 reuse between consecutive fused_moe kernels; x2_l2.py)
# env: DO_X1=1 DO_X2=1 DO_X2NCU=1
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
cd "$VP_DIR" || exit 1
R=$(ls -d $HOME/q?ub/root); PY=$R/venv/sglang/bin/python3
OUT="$VP_DIR/x1_$SLURM_JOB_ID"; mkdir -p "$OUT/tmp"
export PATH=$R/venv/sglang/bin:/usr/local/cuda/bin:$PATH CUDA_HOME=/usr/local/cuda TMPDIR="$OUT/tmp"
export HF_HOME="$HOME/hfh" HF_HUB_OFFLINE=1 TRITON_CACHE_DIR=$VP_DIR/triton-cache-x2
echo "== node $(hostname) $(date -Is)"
RS=$(nvidia-smi --query-gpu=clocks_event_reasons.active --format=csv,noheader | head -1)
nvidia-smi --query-gpu=name,temperature.gpu,power.draw,clocks.sm,clocks_event_reasons.active --format=csv,noheader
if [ $(( RS & 0x88 )) -ne 0 ]; then echo "HW power brake / slowdown on idle GPU -> exit 3"; exit 3; fi
nvidia-smi --query-gpu=timestamp,clocks.sm,power.draw,temperature.gpu,clocks_event_reasons.active --format=csv -lms 1000 > $OUT/gpu.csv 2>&1 &
SMI=$!
if [ "${DO_X1:-1}" = 1 ]; then
  echo "== x1 $(date +%T)"; timeout 900 $VP_DIR/pd/x1bw ${X1_GB:-4} 3 512 > $OUT/x1.csv 2> $OUT/x1.err
  echo "   rc=$?"; cat $OUT/x1.err | head -3 | sed 's/^/   /'; grep "^final" $OUT/x1.csv | awk -F, '{print $2,$3,$4,$6}' | sort -k1,1 -k2,2n | awk '{k=$1" "$2; a[k]=a[k]" "$4; c[k]=$3} END{for(k in a) print "   "k, c[k], a[k]}' | sort -k1,1 -k2,2n
fi
if [ "${DO_X2:-1}" = 1 ]; then
  echo "== x2 timing $(date +%T)"; timeout 600 $PY $VP_DIR/pd/x2_l2.py --out $OUT > $OUT/x2.log 2>&1
  echo "   rc=$?"; grep -E "us \[|done|Error|Traceback" $OUT/x2.log | head -40 | sed 's/^/   /'
fi
if [ "${DO_X2NCU:-1}" = 1 ]; then
  echo "== x2 ncu $(date +%T)"
  timeout 900 ncu --nvtx --nvtx-include "k2/" --cache-control none --clock-control none \
    --metrics dram__bytes_read.sum,lts__t_sector_hit_rate.pct,lts__t_sectors_srcunit_tex_op_read.sum,gpu__time_duration.sum \
    --csv --page raw --log-file $OUT/x2ncu.csv $PY $VP_DIR/pd/x2_l2.py --out $OUT --ncu > $OUT/x2ncu.stdout 2>&1
  echo "   rc=$?"; grep -E "pass|Error|ERR" $OUT/x2ncu.csv | head -3 | sed 's/^/   /'; wc -l $OUT/x2ncu.csv
fi
if [ "${DO_X2PROF:-0}" = 1 ]; then
  for P in 16 512; do
    echo "== x2 profiler P=$P $(date +%T)"; timeout 600 $PY $VP_DIR/pd/x2_l2.py --out $OUT --prof --P $P --reps 10 > $OUT/x2prof_P$P.log 2>&1
    echo "   rc=$?"; grep -E "^prof|Error|Traceback" $OUT/x2prof_P$P.log | head -45 | sed 's/^/   /'
  done
fi
if [ "${DO_X2APP:-0}" = 1 ]; then
  echo "== x2 ncu application replay P=16 $(date +%T)"
  timeout 1000 ncu --replay-mode application --nvtx --nvtx-include "k2/" --cache-control none --clock-control none \
    --metrics dram__bytes_read.sum,lts__t_sector_hit_rate.pct \
    --csv --page raw --log-file $OUT/x2app.csv $PY $VP_DIR/pd/x2_l2.py --out $OUT --ncu --P 16 > $OUT/x2app.stdout 2>&1
  echo "   rc=$?"; grep -iE "pass|error" $OUT/x2app.stdout | head -3 | sed 's/^/   /'; wc -l $OUT/x2app.csv
fi
kill $SMI 2>/dev/null
du -sh $OUT
echo "== done $(date -Is)"
