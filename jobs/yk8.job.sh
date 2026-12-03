#!/bin/bash
#SBATCH --partition=8gpus
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --exclude=25a-hgpn010,25a-hgpn004,25a-hgpn009,25a-hgpn036,25a-hgpn[101-177]
#SBATCH --time=00:20:00
#SBATCH --no-requeue
#SBATCH -J yk8
# Asymmetric memory-affinity coloring (pre-registration in pd/MEASURE.md "不對稱分區：只把施壓者關進一色"):
# src/pd/yld_mp2.py recovers chunk colors (Q1 as yld_mp.py), forces decode = groups 0-4 (mixed sides), gates on the 911704
# anchor, then runs an interleaved victim against pressurers whose data is a fraction f in color 0 (f = 0, 0.25, 0.5, 1).
# YM_SMOKE=1 -> pipeline smoke only (2 GB pool, short arms, one partition; numbers not cited). No set -e / -u (HPC rule).
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
cd "$VP_DIR" || exit 1
TAG=yk8; [ "${YM_SMOKE:-0}" = 1 ] && TAG=yk8s
OUT="$VP_DIR/${TAG}_${SLURM_JOB_ID}"; mkdir -p "$OUT/tmp"; chmod 700 "$OUT"
R=$(ls -d $HOME/q?ub/root); PY=$R/venv/sglang/bin/python3
export PATH=$R/venv/sglang/bin:/usr/local/cuda/bin:$PATH CUDA_HOME=/usr/local/cuda TMPDIR="$OUT/tmp"
export VP_GC_LIB=$VP_DIR/vp_gc.so YK_LIB=$OUT/yld_k.so PYTHONPATH=$VP_DIR/pd
NODE=$(hostname)
echo "== node $NODE $(date -Is) smoke=${YM_SMOKE:-0}"
G=${CUDA_VISIBLE_DEVICES:-0}
RS=$(nvidia-smi -i $G --query-gpu=clocks_event_reasons.active --format=csv,noheader | head -1)
nvidia-smi -i $G --query-gpu=name,uuid,driver_version,temperature.gpu,power.draw,clocks.sm,clocks_event_reasons.active --format=csv,noheader
if [ $(( RS & 0x88 )) -ne 0 ]; then echo "HEALTH FAIL: clocks_event_reasons $RS has 0x8/0x80 (0x80 = HW power brake) -> exit 3"; exit 3; fi
if [ "${YM_SMOKE:-0}" != 1 ]; then
  H2=$(LOAD_S=20 timeout 150 $PY $VP_DIR/pd/health2.py 2>/dev/null | head -1)
  GM=$(echo "$H2" | cut -d, -f5)
  REF=$(awk -F, -v n="$NODE" '$2==n && $9==1 {print $7}' $VP_DIR/x3/node_health.csv | sort -n | head -1)
  [ -z "$REF" ] && REF=1.394
  echo "== health2: $H2  ref_ms $REF"
  OK=$(awk -v g="$GM" -v r="$REF" 'BEGIN{ if (g=="" || g > r*1.05) print 0; else print 1 }')
  if [ "$OK" != 1 ]; then echo "HEALTH FAIL: GEMM $GM ms vs ref $REF (>5%) -> exit 3"; exit 3; fi
fi
( cd $VP_DIR/pd && nvcc -O3 -gencode arch=compute_90a,code=sm_90a -shared -Xcompiler -fPIC yld_k.cu -lcuda -o $OUT/yld_k.so > $OUT/yk_build.log 2>&1 )
echo "== yld_k.so rc=$?"
[ -s $OUT/yld_k.so ] || { tail -20 $OUT/yk_build.log; exit 4; }
nvidia-smi -i $G --query-gpu=timestamp,clocks.sm,power.draw,temperature.gpu,clocks_event_reasons.active --format=csv -lms 500 > $OUT/gpu.csv 2>&1 &
SMI=$!
echo "== yld_mp2 $(date +%T)"
timeout 840 $PY $VP_DIR/pd/yld_mp2.py --out $OUT > $OUT/ymp.log 2>&1; echo "   rc=$? arms $(grep -c '^arm' $OUT/ymp.log)"
grep -vE "^arm " $OUT/ymp.log | cut -c1-400 | sed 's/^/   /' | head -120
kill $SMI 2>/dev/null
$PY $VP_DIR/pd/yld_mp2_an.py $OUT > $OUT/ymp_an.txt 2>&1; echo "== an rc=$?"
rm -rf $OUT/tmp $OUT/yld_k.so
du -sh $OUT
echo "== done $(date -Is)"
