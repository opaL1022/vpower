#!/bin/bash
#SBATCH --partition=8gpus
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --exclude=25a-hgpn004,25a-hgpn007,25a-hgpn008,25a-hgpn009,25a-hgpn010,25a-hgpn036,25a-hgpn[101-177]
#SBATCH --time=00:06:30
#SBATCH --no-requeue
#SBATCH -J yk19
# BWA G2d (pre-registration in pd/MEASURE.md "BWA G2d"; copied from yk18.job.sh; new: build cache keyed on the md5 of the sources):
# src/pd/yld_g2d.py (controllers bwa_ctrl.py + bwa_ctrl2.py, side check yld_side.py, kernels yld_bwa_k.cu + yld_bwa_k2.cu + yld_side_k.cu, analysis yld_g2d_an.py). Everything built / imported lives in the frozen private dir
# $BW (= /work/$USER/vp/bwa, 700); from the shared $VP_DIR it only READS vp_gc.so, x3/node_health.csv and the top-k dump.
# BW_SMOKE=1 -> pipeline smoke (short arms, one rep, gate recorded only; numbers not cited). Submit the smoke with --time=00:02:30 (it fills the build cache; the formal job reuses it).
# No set -e / -u (HPC rule).
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
BW="$VP_DIR/bwa"
cd "$BW" || exit 1
SMOKE=${BW_SMOKE:-0}
TAG=yk19; [ "$SMOKE" = 1 ] && TAG=yk19s
OUT="$BW/${TAG}_${SLURM_JOB_ID}"; mkdir -p "$OUT/tmp"; chmod 700 "$OUT"
R=$(ls -d $HOME/q?ub/root); PY=$R/venv/sglang/bin/python3
export PATH=$R/venv/sglang/bin:/usr/local/cuda/bin:$PATH CUDA_HOME=/usr/local/cuda TMPDIR="$OUT/tmp"
BKEY=$(cat $BW/yld_bwa_k.cu $BW/x3_v6.cu $BW/yld_bwa_k2.cu $BW/yld_side_k.cu | md5sum | cut -c1-12)$(nvcc --version 2>/dev/null | md5sum | cut -c1-6)
BC="$BW/bc_$BKEY"; mkdir -p "$BC"; chmod 700 "$BC"
export VP_GC_LIB=$VP_DIR/vp_gc.so VP_V6_LIB=$BC/x3_v6.so YK_LIB=$BC/yld_bwa_k.so YY_LIB=$BC/yld_bwa_k2.so YS_LIB=$BC/yld_side_k.so PYTHONPATH=$BW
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
echo "== build cache $BC"
bld() { # name, nvcc args...
  local so=$1; shift
  if [ -s $BC/$so ]; then echo "== $so cached"; return 0; fi
  ( cd $BW && nvcc "$@" -o $BC/$so.tmp$$ > $OUT/${so%.so}_build.log 2>&1 ) && mv $BC/$so.tmp$$ $BC/$so
  echo "== $so built rc=$?"; [ -s $BC/$so ] || { tail -20 $OUT/${so%.so}_build.log; exit 4; }
}
bld yld_bwa_k.so -O3 -gencode arch=compute_90a,code=sm_90a -shared -Xcompiler -fPIC yld_bwa_k.cu
bld x3_v6.so -O3 -arch=sm_90a -std=c++17 -shared -Xcompiler -fPIC x3_v6.cu -lcuda
bld yld_bwa_k2.so -O3 -gencode arch=compute_90a,code=sm_90a -shared -Xcompiler -fPIC yld_bwa_k2.cu
bld yld_side_k.so -O3 -gencode arch=compute_90a,code=sm_90a -shared -Xcompiler -fPIC yld_side_k.cu
md5sum $BC/*.so | sed 's/^/   /'
nvidia-smi -i $G --query-gpu=timestamp,clocks.sm,power.draw,temperature.gpu,clocks_event_reasons.active --format=csv -lms 500 > $OUT/gpu.csv 2>&1 &
SMI=$!
echo "== yld_bwa $(date +%T)"
BW_BUDGET_S=${BW_BUDGET_S:-300} timeout 335 $PY $BW/yld_g2d.py --out $OUT > $OUT/ybw.log 2>&1; echo "   rc=$? arms $(grep -c '^arm' $OUT/ybw.log)"
grep -vE "^arm " $OUT/ybw.log | cut -c1-400 | sed 's/^/   /' | head -80
kill $SMI 2>/dev/null
$PY $BW/yld_g2d_an.py $OUT > $OUT/ybw_an.txt 2>&1; echo "== an rc=$?"
head -250 $OUT/ybw_an.txt
rm -rf $OUT/tmp
du -sh $OUT
echo "== done $(date -Is)"
