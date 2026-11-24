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
# X3 job 2: reps of the best configs, one-SM-per-TPC arm, cudaMemcpyBatchAsync CE test, prefetch ncu, side task (x3_phase.py)
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
cd "$VP_DIR" || exit 1
R=$(ls -d $HOME/q?ub/root); PY=$R/venv/sglang/bin/python3
OUT="$VP_DIR/x3_${SLURM_JOB_ID}"; mkdir -p "$OUT/tmp"; chmod 700 "$OUT"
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
echo "== x3bw2 ${X3_WHAT:-job2} $(date +%T)"
timeout ${X3_TO:-720} $BIN ${X3_WHAT:-job2} > $OUT/x3b.csv 2> $OUT/x3b.err
echo "   rc=$? rows=$(wc -l < $OUT/x3b.csv)"; head -2 $OUT/x3b.err | sed 's/^/   /'; grep -E "CUDA|CU |Batch" $OUT/x3b.err | head -5 | sed 's/^/   /'
echo "== ncu prefetch-only DRAM bytes (application replay) $(date +%T)"
MET=gpu__time_duration.sum,dram__bytes_read.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,l1tex__m_l1tex2xbar_req_cycles_active.sum,l1tex__m_l1tex2xbar_req_cycles_stalled.sum,sm__cycles_active.avg
for n in 16 24 48; do
  timeout 120 ncu --replay-mode application --cache-control none --clock-control none -k regex:"k_pfonly" --launch-skip 1 -c 1 \
    --metrics $MET --csv --page raw $BIN one pf $n 16384 > $OUT/ncu_pf_$n.csv 2> $OUT/ncu_pf_$n.err
  echo "   pf $n rc=$?"
done
export VP_GC_LIB=$VP_DIR/vp_gc.so HF_HOME="$HOME/hfh" HF_HUB_OFFLINE=1 TRITON_CACHE_DIR=$VP_DIR/triton-cache-x2
export VP_X3_MOECFG=$VP_DIR/moetune_gc8b/M128.json
echo "== x3_phase sustained (power) $(date +%T)"
timeout 300 $PY $VP_DIR/pd/x3_phase.py > $OUT/x3p.log 2>&1
echo "   rc=$?"; grep -E "^phase|green|Error|Traceback" $OUT/x3p.log | sed 's/^/   /'
echo "== x3_phase ncu $(date +%T)"
PM=gpu__time_duration.sum,sm__throughput.avg.pct_of_peak_sustained_elapsed,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed,dram__throughput.avg.pct_of_peak_sustained_elapsed,dram__bytes_read.sum,sm__cycles_active.avg,launch__grid_size
timeout 420 ncu --nvtx --nvtx-include "x3p/" --clock-control none --metrics $PM --csv --page raw --log-file $OUT/x3pncu.csv $PY $VP_DIR/pd/x3_phase.py --ncu > $OUT/x3pncu.stdout 2>&1
echo "   rc=$?"; tail -2 $OUT/x3pncu.stdout | sed 's/^/   /'; wc -l $OUT/x3pncu.csv
kill $SMI 2>/dev/null
du -sh $OUT
echo "== done $(date -Is)"
