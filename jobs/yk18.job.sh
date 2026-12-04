#!/bin/bash
#SBATCH --partition=8gpus
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --exclude=25a-hgpn004,25a-hgpn007,25a-hgpn008,25a-hgpn009,25a-hgpn010,25a-hgpn036,25a-hgpn[101-177]
#SBATCH --time=00:09:00
#SBATCH --no-requeue
#SBATCH -J yk18
# BWA G2c (pre-registration in pd/MEASURE.md "BWA G2c"; copied from yk17.job.sh):
# src/pd/yld_g2c.py (controllers bwa_ctrl.py + bwa_ctrl2.py, side check yld_side.py, kernels yld_bwa_k.cu + yld_bwa_k2.cu + yld_side_k.cu, analysis yld_g2c_an.py). Everything built / imported lives in the frozen private dir
# $BW (= /work/$USER/vp/bwa, 700); from the shared $VP_DIR it only READS vp_gc.so, x3/node_health.csv and the top-k dump.
# BW_SMOKE=1 -> pipeline smoke (short arms, one rep, gate recorded only; numbers not cited). Submit the smoke with --time=00:03:00.
# No set -e / -u (HPC rule).
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
BW="$VP_DIR/bwa"
cd "$BW" || exit 1
SMOKE=${BW_SMOKE:-0}
TAG=yk18; [ "$SMOKE" = 1 ] && TAG=yk18s
OUT="$BW/${TAG}_${SLURM_JOB_ID}"; mkdir -p "$OUT/tmp"; chmod 700 "$OUT"
R=$(ls -d $HOME/q?ub/root); PY=$R/venv/sglang/bin/python3
export PATH=$R/venv/sglang/bin:/usr/local/cuda/bin:$PATH CUDA_HOME=/usr/local/cuda TMPDIR="$OUT/tmp"
export VP_GC_LIB=$VP_DIR/vp_gc.so VP_V6_LIB=$OUT/x3_v6.so YK_LIB=$OUT/yld_bwa_k.so YY_LIB=$OUT/yld_bwa_k2.so YS_LIB=$OUT/yld_side_k.so PYTHONPATH=$BW
NODE=$(hostname)
echo "== node $NODE $(date -Is) smoke=$SMOKE"
md5sum $BW/*.py $BW/*.cu | sed 's/^/   /'
G=${CUDA_VISIBLE_DEVICES:-0}
RS=$(nvidia-smi -i $G --query-gpu=clocks_event_reasons.active --format=csv,noheader | head -1)
nvidia-smi -i $G --query-gpu=name,uuid,driver_version,temperature.gpu,power.draw,clocks.sm,clocks_event_reasons.active --format=csv,noheader
if [ $(( RS & 0x88 )) -ne 0 ]; then echo "HEALTH FAIL: clocks_event_reasons $RS has 0x8/0x80 (0x80 = HW power brake) -> exit 3"; exit 3; fi
if [ "$SMOKE" != 1 ]; then
  H2=$(LOAD_S=20 timeout 150 $PY $BW/health2.py 2>/dev/null | head -1)
  GM=$(echo "$H2" | cut -d, -f5)
  REF=$(awk -F, -v n="$NODE" '$2==n && $9==1 {print $7}' $VP_DIR/x3/node_health.csv | sort -n | head -1)
  [ -z "$REF" ] && REF=1.394
  echo "== health2: $H2  ref_ms $REF"
  OK=$(awk -v g="$GM" -v r="$REF" 'BEGIN{ if (g=="" || g > r*1.05) print 0; else print 1 }')
  if [ "$OK" != 1 ]; then echo "HEALTH FAIL: GEMM $GM ms vs ref $REF (>5%) -> exit 3"; exit 3; fi
fi
( cd $BW && nvcc -O3 -gencode arch=compute_90a,code=sm_90a -shared -Xcompiler -fPIC yld_bwa_k.cu -o $OUT/yld_bwa_k.so > $OUT/bw_build.log 2>&1 )
echo "== yld_bwa_k.so rc=$?"
( cd $BW && nvcc -O3 -arch=sm_90a -std=c++17 -shared -Xcompiler -fPIC x3_v6.cu -lcuda -o $OUT/x3_v6.so > $OUT/v6_build.log 2>&1 )
echo "== x3_v6.so rc=$?"
[ -s $OUT/yld_bwa_k.so ] || { tail -20 $OUT/bw_build.log; exit 4; }
( cd $BW && nvcc -O3 -gencode arch=compute_90a,code=sm_90a -shared -Xcompiler -fPIC yld_bwa_k2.cu -o $OUT/yld_bwa_k2.so > $OUT/k2_build.log 2>&1 )
echo "== yld_bwa_k2.so rc=$?"
[ -s $OUT/yld_bwa_k2.so ] || { tail -20 $OUT/k2_build.log; exit 4; }
( cd $BW && nvcc -O3 -gencode arch=compute_90a,code=sm_90a -shared -Xcompiler -fPIC yld_side_k.cu -o $OUT/yld_side_k.so > $OUT/side_build.log 2>&1 )
echo "== yld_side_k.so rc=$?"
[ -s $OUT/yld_side_k.so ] || { tail -20 $OUT/side_build.log; exit 4; }
nvidia-smi -i $G --query-gpu=timestamp,clocks.sm,power.draw,temperature.gpu,clocks_event_reasons.active --format=csv -lms 500 > $OUT/gpu.csv 2>&1 &
SMI=$!
echo "== yld_bwa $(date +%T)"
BW_BUDGET_S=${BW_BUDGET_S:-370} timeout 430 $PY $BW/yld_g2c.py --out $OUT > $OUT/ybw.log 2>&1; echo "   rc=$? arms $(grep -c '^arm' $OUT/ybw.log)"
grep -vE "^arm " $OUT/ybw.log | cut -c1-400 | sed 's/^/   /' | head -80
kill $SMI 2>/dev/null
$PY $BW/yld_g2c_an.py $OUT > $OUT/ybw_an.txt 2>&1; echo "== an rc=$?"
head -250 $OUT/ybw_an.txt
rm -rf $OUT/tmp $OUT/yld_bwa_k.so $OUT/x3_v6.so $OUT/yld_bwa_k2.so $OUT/yld_side_k.so
du -sh $OUT
echo "== done $(date -Is)"
