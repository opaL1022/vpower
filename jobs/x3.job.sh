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
# X3: per-SM in-flight binding (x3bw microbench) + ways around it. env: X3_WHAT (default all), DO_NCU (1), X3BIN
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
cd "$VP_DIR" || exit 1
R=$(ls -d $HOME/q?ub/root); PY=$R/venv/sglang/bin/python3
OUT="$VP_DIR/x3_${SLURM_JOB_ID}"; mkdir -p "$OUT/tmp"; chmod 700 "$OUT"
export PATH=$R/venv/sglang/bin:/usr/local/cuda/bin:$PATH CUDA_HOME=/usr/local/cuda TMPDIR="$OUT/tmp"
BIN=${X3BIN:-$VP_DIR/pd/x3bw}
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
echo "== x3bw ${X3_WHAT:-all} $(date +%T)"
timeout ${X3_TO:-1260} $BIN ${X3_WHAT:-all} > $OUT/x3.csv 2> $OUT/x3.err
echo "   rc=$? rows=$(wc -l < $OUT/x3.csv)"; head -3 $OUT/x3.err | sed 's/^/   /'; grep -E "CUDA|CU |not enough" $OUT/x3.err | head -5 | sed 's/^/   /'
if [ "${DO_NCU:-1}" = 1 ]; then
  echo "== ncu points $(date +%T)"
  MET=gpu__time_duration.sum,dram__bytes_read.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,lts__t_sectors_op_read.sum,lts__t_sector_op_read_hit_rate.pct,lts__throughput.avg.pct_of_peak_sustained_elapsed,l1tex__m_xbar2l1tex_read_bytes.sum.per_second,l1tex__m_l1tex2xbar_req_cycles_active.sum,l1tex__m_l1tex2xbar_req_cycles_stalled.sum,lrc__lrc2xbar_cycles_active.sum,lrc__lrc2xbar_cycles_stalled.sum,lts__ltcfabric2lts_cycles_stalled.sum,lts__lts2xbar_cycles_active.sum,sm__cycles_active.avg,smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio,smsp__average_warps_issue_stalled_lg_throttle_per_issue_active.ratio
  i=0
  while read -r tag args; do
    [ -z "$tag" ] && continue
    timeout 180 ncu --replay-mode application --cache-control none --clock-control none -k regex:"k_ldg|k_tma|k_pfonly" --launch-skip 1 -c 1 \
      --metrics $MET --csv --page raw $BIN one $args > $OUT/ncu_$tag.csv 2> $OUT/ncu_$tag.err
    echo "   $tag rc=$?"
  done <<'PTS'
ldg_dram_8 ldg 8 dram 16 4 2 1024 0 0
ldg_l2_8 ldg 8 l2 16 4 2 1024 0 0
ldg_dram_24 ldg 24 dram 16 4 2 1024 0 0
ldg_l2_24 ldg 24 l2 16 4 2 1024 0 0
tma_dram_8 tma 8 dram 16384 6 2 0
tma_l2_8 tma 8 l2 16384 6 2 0
tma_dram_24 tma 24 dram 16384 6 2 0
tma_pf4_8 tma 8 dram 16384 6 2 4
pf_8 pf 8 16384
PTS
fi
kill $SMI 2>/dev/null
du -sh $OUT
echo "== done $(date -Is)"
