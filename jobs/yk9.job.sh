#!/bin/bash
#SBATCH --partition=8gpus
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --exclude=25a-hgpn010,25a-hgpn004,25a-hgpn008,25a-hgpn009,25a-hgpn036,25a-hgpn[101-177]
#SBATCH --time=00:25:00
#SBATCH --no-requeue
#SBATCH -J yk9
# Rate-limited pressurer (pre-registration in pd/MEASURE.md "只切流量、不切記憶體空間：施壓者 HBM 流量限流"):
# src/pd/yld_rl.py caps a 92-SM streaming pressurer's HBM traffic with a per-warp token bucket (yld_rl_k.cu) and measures
# decode-type victims on groups 0-4. Everything it builds/imports lives in its own frozen dir $RL (= /work/$USER/vp/rl);
# from the shared $VP_DIR it only READS vp_gc.so, x3/node_health.csv and the top-k dump.
# YR_SMOKE=1 -> pipeline smoke only (short arms, one rep; numbers not cited). No set -e / -u (HPC rule).
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
RL="$VP_DIR/rl"
cd "$RL" || exit 1
TAG=yk9; [ "${YR_SMOKE:-0}" = 1 ] && TAG=yk9s
OUT="$RL/${TAG}_${SLURM_JOB_ID}"; mkdir -p "$OUT/tmp"; chmod 700 "$OUT"
R=$(ls -d $HOME/q?ub/root); PY=$R/venv/sglang/bin/python3
export PATH=$R/venv/sglang/bin:/usr/local/cuda/bin:$PATH CUDA_HOME=/usr/local/cuda TMPDIR="$OUT/tmp"
export VP_GC_LIB=$VP_DIR/vp_gc.so YK_LIB=$OUT/yld_rl_k.so VP_V6_LIB=$OUT/x3_v6.so PYTHONPATH=$RL
NODE=$(hostname)
echo "== node $NODE $(date -Is) smoke=${YR_SMOKE:-0}"
md5sum $RL/yld_rl.py $RL/yld_rl_k.cu $RL/x3_v6.cu $RL/x3_v6py.py $RL/health2.py | sed 's/^/   /'
G=${CUDA_VISIBLE_DEVICES:-0}
RS=$(nvidia-smi -i $G --query-gpu=clocks_event_reasons.active --format=csv,noheader | head -1)
nvidia-smi -i $G --query-gpu=name,uuid,driver_version,temperature.gpu,power.draw,clocks.sm,clocks_event_reasons.active --format=csv,noheader
if [ $(( RS & 0x88 )) -ne 0 ]; then echo "HEALTH FAIL: clocks_event_reasons $RS has 0x8/0x80 (0x80 = HW power brake) -> exit 3"; exit 3; fi
if [ "${YR_SMOKE:-0}" != 1 ]; then
  H2=$(LOAD_S=20 timeout 150 $PY $RL/health2.py 2>/dev/null | head -1)
  GM=$(echo "$H2" | cut -d, -f5)
  REF=$(awk -F, -v n="$NODE" '$2==n && $9==1 {print $7}' $VP_DIR/x3/node_health.csv | sort -n | head -1)
  [ -z "$REF" ] && REF=1.394
  echo "== health2: $H2  ref_ms $REF"
  OK=$(awk -v g="$GM" -v r="$REF" 'BEGIN{ if (g=="" || g > r*1.05) print 0; else print 1 }')
  if [ "$OK" != 1 ]; then echo "HEALTH FAIL: GEMM $GM ms vs ref $REF (>5%) -> exit 3"; exit 3; fi
fi
# 2 CPUs -> build serially
( cd $RL && nvcc -O3 -gencode arch=compute_90a,code=sm_90a -shared -Xcompiler -fPIC yld_rl_k.cu -o $OUT/yld_rl_k.so > $OUT/rl_build.log 2>&1 )
echo "== yld_rl_k.so rc=$?"
( cd $RL && nvcc -O3 -arch=sm_90a -std=c++17 -shared -Xcompiler -fPIC x3_v6.cu -lcuda -o $OUT/x3_v6.so > $OUT/v6_build.log 2>&1 )
echo "== x3_v6.so rc=$?"
[ -s $OUT/yld_rl_k.so ] || { tail -20 $OUT/rl_build.log; exit 4; }
nvidia-smi -i $G --query-gpu=timestamp,clocks.sm,power.draw,temperature.gpu,clocks_event_reasons.active --format=csv -lms 500 > $OUT/gpu.csv 2>&1 &
SMI=$!
echo "== yld_rl $(date +%T)"
timeout 900 $PY $RL/yld_rl.py --out $OUT > $OUT/yrl.log 2>&1; echo "   rc=$? arms $(grep -c '^arm' $OUT/yrl.log)"
grep -vE "^arm " $OUT/yrl.log | cut -c1-400 | sed 's/^/   /' | head -80
kill $SMI 2>/dev/null
$PY $RL/yld_rl_an.py $OUT > $OUT/yrl_an.txt 2>&1; echo "== an rc=$?"
cat $OUT/yrl_an.txt | head -120
rm -rf $OUT/tmp $OUT/yld_rl_k.so $OUT/x3_v6.so
du -sh $OUT
echo "== done $(date -Is)"
