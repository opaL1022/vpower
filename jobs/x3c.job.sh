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
# X3 (cont.): X3C_WHAT=moe -> x3_moe.py (Triton config sweep + in-kernel L2 prefetch, 24/40/48 SM) + ncu on finalists;
#              X3C_WHAT=graph -> x3_graphpd.py (graph-captured decode48/prefill84 concurrency, power-only burner arms)
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
cd "$VP_DIR" || exit 1
R=$(ls -d $HOME/q?ub/root); PY=$R/venv/sglang/bin/python3
OUT="$VP_DIR/x3c_${SLURM_JOB_ID}"; mkdir -p "$OUT/tmp"; chmod 700 "$OUT"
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
echo "== health2: $H  ref_ms $REF  (60 s load clock ${CK} MHz, record only: every node power-caps ~1,450 MHz under this load)"
OK=$(awk -v g="$GM" -v r="$REF" 'BEGIN{ if (g=="" || g > r*1.05) print 0; else print 1 }')
echo "$(date +%F),$NODE,$G,$RS,,,${GM},$REF,$OK,$SLURM_JOB_ID,$CK" >> $OUT/node_health_row.csv
if [ "$OK" != 1 ]; then echo "HEALTH FAIL: GEMM $GM ms vs ref $REF (>5%) -> exit 3"; exit 3; fi
nvidia-smi -i $G --query-gpu=timestamp,clocks.sm,power.draw,temperature.gpu,clocks_event_reasons.active --format=csv -lms 1000 > $OUT/gpu.csv 2>&1 &
SMI=$!
export VP_GC_LIB=$VP_DIR/vp_gc.so HF_HOME="$HOME/hfh" HF_HUB_OFFLINE=1 TRITON_CACHE_DIR=$VP_DIR/triton-cache-x3
export VP_X3_MOECFG=$VP_DIR/moetune_gc8b/M128.json VP_BURN_LIB=$VP_DIR/pd/x3_burn.so
if [ -n "${FA3_SECTIONS_TAGS:-}" ]; then
  for t in $FA3_SECTIONS_TAGS; do
    L=stock; [ $t = stock ] || L=$VP_DIR/fa3vp/lib/vp_$t.so
    timeout 300 ncu --replay-mode application --nvtx --nvtx-include "x3k/" -k regex:"device_kernel" --clock-control none \
      --section SpeedOfLight --section ComputeWorkloadAnalysis --section WarpStateStats --section InstructionStats --section Occupancy \
      --metrics sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active,sm__inst_executed_pipe_xu.avg.pct_of_peak_sustained_active,smsp__issue_active.avg.pct_of_peak_sustained_active,dram__throughput.avg.pct_of_peak_sustained_elapsed \
      --csv --page details --log-file $OUT/ncusec_$t.csv $PY $VP_DIR/pd/x3_fa3k.py --out $OUT/ncu_run --lib $L --tag $t --ncu > $OUT/ncusec_$t.stdout 2>&1
    echo "   fa3 sections $t rc=$?"
  done
fi
if [ -n "${STALL_RUN:-}" ]; then
  SM=smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio,smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio,smsp__average_warps_issue_stalled_wait_per_issue_active.ratio,smsp__average_warps_issue_stalled_math_pipe_throttle_per_issue_active.ratio,smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio,smsp__average_warps_issue_stalled_lg_throttle_per_issue_active.ratio,smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio,smsp__average_warps_issue_stalled_membar_per_issue_active.ratio,smsp__average_warps_issue_stalled_sleeping_per_issue_active.ratio,smsp__average_warps_issue_stalled_dispatch_stall_per_issue_active.ratio,smsp__average_warps_issue_stalled_not_selected_per_issue_active.ratio,smsp__average_warps_issue_stalled_selected_per_issue_active.ratio,smsp__average_warps_issue_stalled_drain_per_issue_active.ratio,smsp__average_warps_issue_stalled_no_instruction_per_issue_active.ratio,smsp__average_warps_issue_stalled_branch_resolving_per_issue_active.ratio,smsp__average_warps_issue_stalled_imc_miss_per_issue_active.ratio,smsp__average_warps_issue_stalled_tex_throttle_per_issue_active.ratio,smsp__average_warps_issue_stalled_misc_per_issue_active.ratio,smsp__average_warps_issue_stalled_gmma_per_issue_active.ratio,smsp__average_warps_issue_stalled_math_pipe_throttle_per_issue_active.ratio,smsp__warps_active.avg.per_cycle_active,gpu__time_duration.sum,l1tex__m_xbar2l1tex_read_bytes.sum.per_second,l1tex__data_pipe_lsu_wavefronts_mem_shared.sum,l1tex__t_requests_pipe_lsu_mem_global_op_ldgsts.sum,lts__t_sector_op_read_hit_rate.pct
  timeout 200 ncu --replay-mode application --nvtx --nvtx-include "x3k/" -k regex:"device_kernel" --clock-control none --metrics $SM --csv --page raw \
    --log-file $OUT/stall_fa3.csv $PY $VP_DIR/pd/x3_fa3k.py --out $OUT/ncu_run --lib stock --tag stock --ncu > $OUT/stall_fa3.stdout 2>&1
  echo "   stall fa3 rc=$?"
  echo '[["up", {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 128, "GROUP_SIZE_M": 1, "num_warps": 4, "num_stages": 3, "USE_TMA": true}, 40], ["down", {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 64, "GROUP_SIZE_M": 1, "num_warps": 4, "num_stages": 3, "USE_TMA": true}, 40]]' > $OUT/stall_list.json
  timeout 300 ncu --nvtx --nvtx-include "x3m/" -k regex:fused_moe_kernel --clock-control none --metrics $SM --csv --page raw \
    --log-file $OUT/stall_moe.csv $PY $VP_DIR/pd/x3_moe.py --out $OUT/ncu_run2 --ncu $OUT/stall_list.json > $OUT/stall_moe.stdout 2>&1
  echo "   stall moe rc=$?"
fi
if [ "${X3C_WHAT:-kern}" = kern ] && [ "${DO_FA3:-1}" = 1 ]; then
  echo "== x3_fa3 $(date +%T)"
  timeout 300 $PY $VP_DIR/pd/x3_fa3.py --out $OUT > $OUT/x3f.log 2>&1
  echo "   rc=$?"; grep -E "Traceback|Error|done" $OUT/x3f.log | head -5 | sed 's/^/   /'
  if [ -f $OUT/x3f_ncu_list.json ]; then
    FM=gpu__time_duration.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,dram__bytes_read.sum,launch__grid_size,launch__occupancy_limit_shared_mem,sm__warps_active.avg.pct_of_peak_sustained_active,launch__waves_per_multiprocessor
    timeout 240 ncu --nvtx --nvtx-include "x3f/" --cache-control all --clock-control none --metrics $FM --csv --page raw \
      --log-file $OUT/x3fncu.csv $PY $VP_DIR/pd/x3_fa3.py --out $OUT/ncu_run --ncu $OUT/x3f_ncu_list.json > $OUT/x3fncu.stdout 2>&1
    echo "   fa3 ncu rc=$?"; wc -l $OUT/x3fncu.csv
  fi
fi
if [ "${X3C_WHAT:-kern}" = kern ]; then
  if [ "${DO_MOE:-1}" = 1 ]; then echo "== x3_moe $(date +%T)"
  timeout ${X3M_TO:-1150} $PY $VP_DIR/pd/x3_moe.py --out $OUT ${X3M_ARGS:-} > $OUT/x3m.log 2>&1
  echo "   rc=$?"; grep -E "routing|sweep|done|Traceback|Error" $OUT/x3m.log | head -20 | sed 's/^/   /'; fi
  if [ "${DO_MOENCU:-1}" = 1 ] && [ -f ${X3M_LIST:-$OUT/x3m_ncu_list.json} ]; then
    echo "== x3_moe ncu $(date +%T)"
    MM=gpu__time_duration.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,dram__bytes_read.sum,sm__warps_active.avg.pct_of_peak_sustained_active,launch__occupancy_limit_shared_mem,launch__occupancy_limit_registers,launch__grid_size,l1tex__m_xbar2l1tex_read_bytes.sum.per_second,lts__t_sector_op_read_hit_rate.pct
    timeout 420 ncu --nvtx --nvtx-include "x3m/" -k regex:fused_moe_kernel --cache-control all --clock-control none --metrics $MM --csv --page raw \
      --log-file $OUT/x3mncu.csv $PY $VP_DIR/pd/x3_moe.py --out $OUT/ncu_run --ncu ${X3M_LIST:-$OUT/x3m_ncu_list.json} > $OUT/x3mncu.stdout 2>&1
    echo "   rc=$?"; tail -1 $OUT/x3mncu.stdout | sed 's/^/   /'; wc -l $OUT/x3mncu.csv
  fi
else
  echo "== x3_graphpd $(date +%T)"
  timeout ${X3G_TO:-900} $PY $VP_DIR/pd/x3_graphpd.py > $OUT/x3g.log 2>&1
  echo "   rc=$?"; grep -E "^arm|captured|green|Traceback|Error" $OUT/x3g.log | sed 's/^/   /'
fi
kill $SMI 2>/dev/null
rm -rf $OUT/tmp
du -sh $OUT
echo "== done $(date -Is)"
