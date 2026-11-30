#!/bin/bash
#SBATCH --partition=8gpus
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --exclude=25a-hgpn010,25a-hgpn004,25a-hgpn009,25a-hgpn036,25a-hgpn[101-177]
#SBATCH --time=00:25:00
#SBATCH --no-requeue
#SBATCH -J zk7
# A4 microbench (a4_share.cu): S (decode/prefill on separate green contexts) vs C (cluster: decode CTA multicasts W
# tiles to prefill CTAs; ctl / nowait / lock) vs M (one mixed GEMM). Build in job; smoke first, stop on BAD/error.
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
cd "$VP_DIR" || exit 1
OUT="$VP_DIR/zk7_${SLURM_JOB_ID}"; mkdir -p "$OUT/tmp"; chmod 700 "$OUT"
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
echo "== sustained $(date +%T)"
A4_REPS=3 A4_SECS=1.5 A4_DG=4 A4_ARMS=D132,P132,M132,S_dis,C2_ctl,C3_ctl,C4_ctl,C2_nowait,C3_nowait,C4_nowait,C2_lock2,C3_lock2,C4_lock2,C2_lockL,C3_lockL,C4_lockL \
  timeout 400 $OUT/a4 > $OUT/full.csv 2> $OUT/full.err; echo "   rc=$? rows $(wc -l < $OUT/full.csv) bad $(grep -c BAD $OUT/full.csv)"
echo "== ncu: one timed launch, dram read only, 3 runs per arm $(date +%T)"
for A in C2_nowait C3_nowait C4_nowait C2_lockL C3_lockL C4_lockL C3_ctl C3_lock2 M132; do for i in 1 2 3; do
  A4_REPS=1 A4_SECS=0 A4_N1=1 A4_ARMS=$A timeout 150 ncu --replay-mode application --cache-control none --clock-control none -k regex:"k_solo|k_clu" --launch-skip 4 --launch-count 1 \
    --metrics dram__bytes_read.sum --csv --page raw --log-file $OUT/ncu_${A}_$i.csv $OUT/a4 > $OUT/ncu_${A}_$i.out 2> $OUT/ncu_${A}_$i.err
  echo "   $A $i rc=$? $(grep -c "^$A," $OUT/ncu_${A}_$i.out) rows; $(grep "^$A," $OUT/ncu_${A}_$i.out | cut -d, -f12,13 | tr '\n' ' ') MB $(grep -o '"dram__bytes_read.sum","[^"]*","[^"]*"' $OUT/ncu_${A}_$i.csv | tail -1)"
done; done
kill $SMI 2>/dev/null
rm -rf $OUT/tmp
du -sh $OUT
echo "== done $(date -Is)"
