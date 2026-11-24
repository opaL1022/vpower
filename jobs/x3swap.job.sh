#!/bin/bash
#SBATCH --partition=8gpus
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --exclude=25a-hgpn010,25a-hgpn004,25a-hgpn[101-177]
#SBATCH --time=00:29:00
#SBATCH --no-requeue
# X3 (cont. 4): split-KV GQA decode without 8x row padding (x3_swap.py, Triton). env SWAP_TO, SWAP_NCU ("cfg|nsm,...")
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
cd "$VP_DIR" || exit 1
R=$(ls -d $HOME/q?ub/root); PY=$R/venv/sglang/bin/python3
OUT="$VP_DIR/x3swap_${SLURM_JOB_ID}"; mkdir -p "$OUT/tmp"; chmod 700 "$OUT"
export PATH=$R/venv/sglang/bin:/usr/local/cuda/bin:$PATH CUDA_HOME=/usr/local/cuda TMPDIR="$OUT/tmp"
BIN=${X3BIN:-$VP_DIR/pd/x3bw2}
NODE=$(hostname)
echo "== node $NODE $(date -Is) bin $BIN"
G=${CUDA_VISIBLE_DEVICES:-0}
RS=$(nvidia-smi -i $G --query-gpu=clocks_event_reasons.active --format=csv,noheader | head -1)
nvidia-smi -i $G --query-gpu=name,temperature.gpu,power.draw,clocks.sm,clocks_event_reasons.active --format=csv,noheader
if [ $(( RS & 0x88 )) -ne 0 ]; then echo "HEALTH FAIL: clocks_event_reasons $RS has 0x8/0x80 -> exit 3"; exit 3; fi
H=$(timeout 200 $PY $VP_DIR/pd/health2.py 2>/dev/null | head -1)
GM=$(echo "$H" | cut -d, -f5); CK=$(echo "$H" | cut -d, -f6)
REF=$(awk -F, -v n="$NODE" '$2==n && $9==1 {print $7}' $VP_DIR/x3/node_health.csv | sort -n | head -1)
[ -z "$REF" ] && REF=1.394
echo "== health2: $H  ref_ms $REF  (60 s load clock ${CK} MHz, record only)"
OK=$(awk -v g="$GM" -v r="$REF" 'BEGIN{ if (g=="" || g > r*1.05) print 0; else print 1 }')
echo "$(date +%F),$NODE,$G,$RS,,,${GM},$REF,$OK,$SLURM_JOB_ID" >> $OUT/node_health_row.csv
if [ "$OK" != 1 ]; then echo "HEALTH FAIL: GEMM $GM ms vs ref $REF (>5%) -> exit 3"; exit 3; fi
nvidia-smi -i $G --query-gpu=timestamp,clocks.sm,power.draw,temperature.gpu,clocks_event_reasons.active --format=csv -lms 1000 > $OUT/gpu.csv 2>&1 &
SMI=$!
export VP_GC_LIB=$VP_DIR/vp_gc.so TRITON_CACHE_DIR=$VP_DIR/triton-cache-x3s
if [ "${BUILD_V6:-0}" = 1 ]; then
  echo "== build x3_v6.so $(date +%T)"
  ( cd $VP_DIR/pd && nvcc -O3 -arch=sm_90a -std=c++17 -shared -Xcompiler -fPIC -Xptxas -v x3_v6.cu -lcuda -o $OUT/x3_v6.so > $OUT/v6_build.log 2>&1 ); echo "   rc=$?"
  grep -E "error|spill|registers" $OUT/v6_build.log | grep -E "error|bytes spill|Used" | sort | uniq -c | head -12 | sed 's/^/   /'
  export VP_V6_LIB=$OUT/x3_v6.so PYTHONPATH=$VP_DIR/pd
  [ -f $OUT/x3_v6.so ] && { timeout 300 $PY $VP_DIR/pd/x3_v6_test.py > $OUT/v6_test.log 2>&1; TRC=$?; echo "   test rc=$TRC"; grep -E "PASS|FAIL|graph|\"cfg\": 1404|max_rel\": [0-9.]*e-0?[0-2]" $OUT/v6_test.log | tail -14 | sed 's/^/   /'; }
  [ "${TRC:-1}" = 0 ] || DO_SWEEP=0
fi
if [ "${DO_SWEEP:-1}" = 1 ]; then
  for PR in ${PROMOS:-3}; do
    mkdir -p $OUT/pr$PR
    echo "== swap sweep L2 promotion $PR $(date +%T)"; VP_V6_L2PROMO=$PR timeout ${SWAP_TO:-1500} $PY $VP_DIR/pd/x3_swap.py --out $OUT/pr$PR > $OUT/pr$PR/x3s.log 2>&1
    echo "   rc=$?"; grep -E "Traceback|done" $OUT/pr$PR/x3s.log | cut -c1-250 | sed 's/^/   /'
  done
fi
if [ -n "${SWAP_NCU:-}" ]; then
  NM=lts__t_sector_hit_rate.pct,gpu__time_duration.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,dram__bytes_read.sum,launch__grid_size,launch__block_size,launch__waves_per_multiprocessor,dram__bytes_write.sum,sm__warps_active.avg.pct_of_peak_sustained_active,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active,sm__inst_executed_pipe_xu.avg.pct_of_peak_sustained_active,smsp__issue_active.avg.pct_of_peak_sustained_active,launch__registers_per_thread,launch__occupancy_limit_shared_mem,launch__occupancy_limit_registers,launch__occupancy_limit_warps,l1tex__m_xbar2l1tex_read_bytes.sum.per_second,smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio,smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio,smsp__average_warps_issue_stalled_math_pipe_throttle_per_issue_active.ratio,smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio,smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio,smsp__average_warps_issue_stalled_wait_per_issue_active.ratio,smsp__average_warps_issue_stalled_not_selected_per_issue_active.ratio,smsp__average_warps_issue_stalled_lg_throttle_per_issue_active.ratio,smsp__average_warps_issue_stalled_dispatch_stall_per_issue_active.ratio,smsp__warps_active.avg.per_cycle_active,sm__cycles_active.avg
  # one ncu process per item (850395: with several items in one process only the first kernel was profiled)
  NI=0
  for IT in $(echo "$SWAP_NCU" | tr ',' ' '); do
    NI=$((NI+1))
    # item "cfg|nsm" or "cfg|nsm|promo" (promo -> VP_V6_L2PROMO for the v6 tensor maps)
    PRM=$(echo "$IT" | cut -s -d'|' -f3); ITM=$(echo "$IT" | cut -d'|' -f1,2)
    VP_V6_L2PROMO=${PRM:-3} timeout 200 ncu --replay-mode ${NCU_REPLAY:-kernel} --nvtx --nvtx-include "x3s/" -k regex:"${NCU_K:-_stage|vp6_kernel}" --clock-control none --metrics $NM${NM_EXTRA:+,$NM_EXTRA} --csv --page raw --log-file $OUT/ncu_swap_$NI.csv $PY $VP_DIR/pd/x3_swap.py --out $OUT/ncu_run --ncu "$ITM" > $OUT/ncu_swap_$NI.stdout 2>&1; echo "   ncu $IT rc=$?"
  done
fi
if [ -n "${FA3_NCU:-}" ]; then
  timeout 300 ncu --replay-mode application --nvtx --nvtx-include "x3s/" --clock-control none --metrics $NM --csv --page raw --log-file $OUT/ncu_fa3.csv $PY $VP_DIR/pd/x3_swap.py --out $OUT/ncu_run2 --ncu "$FA3_NCU" > $OUT/ncu_fa3.stdout 2>&1; echo "   ncu fa3 rc=$?"
fi
kill $SMI 2>/dev/null
rm -rf $OUT/tmp $OUT/ncu_run $OUT/ncu_run2
du -sh $OUT
echo "== done $(date -Is)"
