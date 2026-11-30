#!/bin/bash
#SBATCH --partition=8gpus
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --exclude=25a-hgpn010,25a-hgpn004,25a-hgpn009,25a-hgpn036,25a-hgpn[101-177]
#SBATCH --time=00:29:00
#SBATCH --no-requeue
#SBATCH -J zk6
# A4 microbench (a4_share.cu): S (decode/prefill on separate green contexts) vs C (cluster: decode CTA multicasts W
# tiles to prefill CTAs; ctl / nowait / lock) vs M (one mixed GEMM). Build in job; smoke first, stop on BAD/error.
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
cd "$VP_DIR" || exit 1
OUT="$VP_DIR/zk6_${SLURM_JOB_ID}"; mkdir -p "$OUT/tmp"; chmod 700 "$OUT"
export PATH=/usr/local/cuda/bin:$PATH CUDA_HOME=/usr/local/cuda TMPDIR="$OUT/tmp"
R=$(ls -d $HOME/q?ub/root); PY=$R/venv/sglang/bin/python3
NODE=$(hostname)
echo "== node $NODE $(date -Is)"
G=${CUDA_VISIBLE_DEVICES:-0}
RS=$(nvidia-smi -i $G --query-gpu=clocks_event_reasons.active --format=csv,noheader | head -1)
nvidia-smi -i $G --query-gpu=name,temperature.gpu,power.draw,clocks.sm,clocks_event_reasons.active --format=csv,noheader
if [ $(( RS & 0x88 )) -ne 0 ]; then echo "HEALTH FAIL: clocks_event_reasons $RS has 0x8/0x80 -> exit 3"; exit 3; fi
H=$(timeout 200 $PY $VP_DIR/pd/health2.py 2>/dev/null | head -1)
GM=$(echo "$H" | cut -d, -f5)
REF=$(awk -F, -v n="$NODE" '$2==n && $9==1 {print $7}' $VP_DIR/x3/node_health.csv | sort -n | head -1)
[ -z "$REF" ] && REF=1.394
echo "== health2: $H  ref_ms $REF"
OK=$(awk -v g="$GM" -v r="$REF" 'BEGIN{ if (g=="" || g > r*1.05) print 0; else print 1 }')
if [ "$OK" != 1 ]; then echo "HEALTH FAIL: GEMM $GM ms vs ref $REF (>5%) -> exit 3"; exit 3; fi
nvidia-smi -i $G --query-gpu=timestamp,clocks.sm,power.draw,temperature.gpu,clocks_event_reasons.active --format=csv -lms 200 > $OUT/gpu.csv 2>&1 &
SMI=$!
echo "== build $(date +%T)"
( cd $VP_DIR/pd && nvcc -O3 -gencode arch=compute_90a,code=sm_90a -std=c++17 a4_share.cu -lcuda -o $OUT/a4 > $OUT/build.log 2>&1 ); echo "   rc=$?"; grep -E " error" $OUT/build.log | head -5
[ -x $OUT/a4 ] || { kill $SMI; exit 4; }
echo "== smoke $(date +%T)"
A4_REPS=1 A4_SECS=0.3 timeout 240 $OUT/a4 > $OUT/smoke.csv 2> $OUT/smoke.err; RC=$?
echo "   rc=$RC"; cat $OUT/smoke.err | sed 's/^/   /' | head -60; cat $OUT/smoke.csv | sed 's/^/   /'
if [ $RC != 0 ] || grep -q BAD $OUT/smoke.csv; then echo "SMOKE FAIL -> stop"; kill $SMI; exit 5; fi
if [ "${DO_FULL:-1}" = 1 ]; then
  echo "== full DG=4 $(date +%T)"
  A4_REPS=3 A4_SECS=1.5 A4_DG=4 timeout 600 $OUT/a4 > $OUT/full_dg4.csv 2> $OUT/full_dg4.err; echo "   rc=$? rows $(wc -l < $OUT/full_dg4.csv) bad $(grep -c BAD $OUT/full_dg4.csv)"
  echo "== S arms DG=5 $(date +%T)"
  A4_REPS=3 A4_SECS=1.5 A4_DG=5 A4_ARMS=Dg,Pg,S_dis,S_ali timeout 300 $OUT/a4 > $OUT/s_dg5.csv 2> $OUT/s_dg5.err; echo "   rc=$? rows $(wc -l < $OUT/s_dg5.csv)"
fi
if [ "${DO_NCU:-1}" = 1 ]; then
  echo "== ncu bytes $(date +%T)"
  for A in D132 P132 M132 Dg Pg S_dis C2_ctl C2_nowait C2_lock C2_lock2 C3_ctl C3_nowait C3_lock C3_lock2 C4_ctl C4_nowait C4_lock C4_lock2; do
    SK=4; CN=1; [ $A = S_dis ] && { SK=6; CN=2; }
    A4_REPS=1 A4_SECS=0 A4_ARMS=$A timeout 200 ncu --replay-mode application --cache-control none --clock-control none -k regex:"k_solo|k_clu" --launch-skip $SK --launch-count $CN \
      --metrics dram__bytes_read.sum,dram__bytes_write.sum,gpu__time_duration.sum,lts__t_sector_hit_rate.pct --csv --page raw \
      --log-file $OUT/ncu_$A.csv $OUT/a4 > $OUT/ncu_$A.out 2> $OUT/ncu_$A.err; echo "   $A rc=$?"
  done
fi
kill $SMI 2>/dev/null
rm -rf $OUT/tmp
du -sh $OUT
echo "== done $(date -Is)"
