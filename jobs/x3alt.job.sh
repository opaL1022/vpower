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
# X3 (cont. 3): off-the-shelf decode attention (x3_attn_alt.py) and decode MoE (x3_moe_alt.py) backends. env DO_ATTN DO_MOE ATTN_NCU MOE_NCU
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
cd "$VP_DIR" || exit 1
R=$(ls -d $HOME/q?ub/root); PY=$R/venv/sglang/bin/python3
OUT="$VP_DIR/x3alt_${SLURM_JOB_ID}"; mkdir -p "$OUT/tmp"; chmod 700 "$OUT"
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
export VP_GC_LIB=$VP_DIR/vp_gc.so HF_HOME="$HOME/hfh" HF_HUB_OFFLINE=1 TRITON_CACHE_DIR=$VP_DIR/triton-cache-x3
export SGLANG_MOE_CONFIG_DIR=$VP_DIR/moecfg_gc6b_dec
if [ "${DO_ATTN:-1}" = 1 ]; then
  echo "== attn alt $(date +%T)"; timeout ${ATTN_TO:-700} $PY $VP_DIR/pd/x3_attn_alt.py --out $OUT > $OUT/x3a.log 2>&1
  echo "   rc=$?"; grep -E "^\{" $OUT/x3a.log | cut -c1-220 | sed 's/^/   /'
fi
if [ "${DO_MOE:-1}" = 1 ]; then
  echo "== moe alt $(date +%T)"; timeout ${MOE_TO:-700} $PY $VP_DIR/pd/x3_moe_alt.py --out $OUT > $OUT/x3b.log 2>&1
  echo "   rc=$?"; grep -E "^\{" $OUT/x3b.log | cut -c1-260 | sed 's/^/   /'
fi
NM=${NM_OVERRIDE:-gpu__time_duration.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,dram__bytes_read.sum,dram__bytes_write.sum,launch__grid_size,launch__block_size,launch__waves_per_multiprocessor,launch__occupancy_limit_shared_mem,launch__occupancy_limit_registers,sm__warps_active.avg.pct_of_peak_sustained_active,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active,sm__inst_executed_pipe_xu.avg.pct_of_peak_sustained_active,smsp__issue_active.avg.pct_of_peak_sustained_active,smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio,smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio,smsp__average_warps_issue_stalled_wait_per_issue_active.ratio,smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio,smsp__average_warps_issue_stalled_math_pipe_throttle_per_issue_active.ratio,smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio,smsp__average_warps_issue_stalled_not_selected_per_issue_active.ratio,l1tex__m_xbar2l1tex_read_bytes.sum.per_second}
if [ -n "${ATTN_NCU:-}" ]; then
  timeout 300 ncu --replay-mode application --nvtx --nvtx-include "x3a/" --clock-control none --metrics $NM --csv --page raw --log-file $OUT/ncu_attn.csv $PY $VP_DIR/pd/x3_attn_alt.py --out $OUT/ncu_run --ncu "$ATTN_NCU" > $OUT/ncu_attn.stdout 2>&1; echo "   ncu attn rc=$?"
fi
if [ -n "${MOE_NCU:-}" ]; then
  timeout 300 ncu --replay-mode application --nvtx --nvtx-include "x3b/" --clock-control none --metrics $NM --csv --page raw --log-file $OUT/ncu_moe.csv $PY $VP_DIR/pd/x3_moe_alt.py --out $OUT/ncu_run --ncu "$MOE_NCU" > $OUT/ncu_moe.stdout 2>&1; echo "   ncu moe rc=$?"
fi
kill $SMI 2>/dev/null
rm -rf $OUT/tmp $OUT/ncu_run
du -sh $OUT
echo "== done $(date -Is)"
