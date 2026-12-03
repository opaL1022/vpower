#!/bin/bash
#SBATCH --partition=8gpus
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --exclude=25a-hgpn004,25a-hgpn007,25a-hgpn008,25a-hgpn009,25a-hgpn010,25a-hgpn036,25a-hgpn[101-177]
#SBATCH --time=00:25:00
#SBATCH --no-requeue
#SBATCH -J yk10
# Two gap-filling microbenches for the isolation-spectrum table (pre-registrations in pd/MEASURE.md):
#   E1 "只切流量（續）：真實 fused_moe 施壓者用 SM 數間接限流"    : src/pd/yld_pm.py (+ ncu byte model yld_pm_ncu.py, analysis yld_pm_an.py)
#   E2 "只切時間：Tally 型 prefill kernel 切片 vs 有界讓路 Y"      : src/pd/yld_slice.py (--check gate, then bench; analysis yld_slice_an.py)
# Everything built / imported lives in the frozen private dir $GP (= /work/$USER/vp/gap, 700); from the shared $VP_DIR it only READS
# vp_gc.so, x3/node_health.csv and the top-k dump. vp_Y.so is a frozen copy of fa3vp/lib/vp_Y.so (built by job 893717, not rebuilt).
# GP_SMOKE=1 -> pipeline smoke (short arms, one rep, gates recorded only; numbers not cited). GP_EXP=1|2|12 selects experiments.
# No set -e / -u (HPC rule).
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
GP="$VP_DIR/gap"
cd "$GP" || exit 1
SMOKE=${GP_SMOKE:-0}; EXP=${GP_EXP:-12}
TAG=yk10; [ "$SMOKE" = 1 ] && TAG=yk10s
OUT="$GP/${TAG}_${SLURM_JOB_ID}"; mkdir -p "$OUT/tmp"; chmod 700 "$OUT"
R=$(ls -d $HOME/q?ub/root); PY=$R/venv/sglang/bin/python3
export PATH=$R/venv/sglang/bin:/usr/local/cuda/bin:$PATH CUDA_HOME=/usr/local/cuda TMPDIR="$OUT/tmp"
export VP_GC_LIB=$VP_DIR/vp_gc.so VP_V6_LIB=$OUT/x3_v6.so PYTHONPATH=$GP
NODE=$(hostname)
echo "== node $NODE $(date -Is) smoke=$SMOKE exp=$EXP"
md5sum $GP/*.py $GP/*.cu $GP/vp_Y.so | sed 's/^/   /'
G=${CUDA_VISIBLE_DEVICES:-0}
RS=$(nvidia-smi -i $G --query-gpu=clocks_event_reasons.active --format=csv,noheader | head -1)
nvidia-smi -i $G --query-gpu=name,uuid,driver_version,temperature.gpu,power.draw,clocks.sm,clocks_event_reasons.active --format=csv,noheader
if [ $(( RS & 0x88 )) -ne 0 ]; then echo "HEALTH FAIL: clocks_event_reasons $RS has 0x8/0x80 (0x80 = HW power brake) -> exit 3"; exit 3; fi
if [ "$SMOKE" != 1 ]; then
  H2=$(LOAD_S=20 timeout 150 $PY $GP/health2.py 2>/dev/null | head -1)
  GM=$(echo "$H2" | cut -d, -f5)
  REF=$(awk -F, -v n="$NODE" '$2==n && $9==1 {print $7}' $VP_DIR/x3/node_health.csv | sort -n | head -1)
  [ -z "$REF" ] && REF=1.394
  echo "== health2: $H2  ref_ms $REF"
  OK=$(awk -v g="$GM" -v r="$REF" 'BEGIN{ if (g=="" || g > r*1.05) print 0; else print 1 }')
  if [ "$OK" != 1 ]; then echo "HEALTH FAIL: GEMM $GM ms vs ref $REF (>5%) -> exit 3"; exit 3; fi
fi
nvidia-smi -i $G --query-gpu=timestamp,clocks.sm,power.draw,temperature.gpu,clocks_event_reasons.active --format=csv -lms 500 > $OUT/gpu.csv 2>&1 &
SMI=$!

if [[ "$EXP" == *1* ]]; then
  ( cd $GP && nvcc -O3 -gencode arch=compute_90a,code=sm_90a -shared -Xcompiler -fPIC yld_rl_k.cu -o $OUT/yld_rl_k.so > $OUT/rl_build.log 2>&1 )
  echo "== yld_rl_k.so rc=$?"
  ( cd $GP && nvcc -O3 -arch=sm_90a -std=c++17 -shared -Xcompiler -fPIC x3_v6.cu -lcuda -o $OUT/x3_v6.so > $OUT/v6_build.log 2>&1 )
  echo "== x3_v6.so rc=$?"
  if [ -s $OUT/yld_rl_k.so ]; then
    echo "== E1 yld_pm $(date +%T)"
    [ "$SMOKE" = 1 ] && export PM_SMOKE=1
    YK_LIB=$OUT/yld_rl_k.so timeout 600 $PY $GP/yld_pm.py --out $OUT > $OUT/ypm.log 2>&1; echo "   rc=$? arms $(grep -c '^arm' $OUT/ypm.log)"
    grep -vE "^arm " $OUT/ypm.log | cut -c1-400 | sed 's/^/   /' | head -60
    echo "== E1 ncu $(date +%T)"
    echo 2 > $OUT/ncu_ncall
    NCALL=2 timeout 300 ncu --nvtx --nvtx-include "pm/" --cache-control none \
      --metrics dram__bytes_read.sum,dram__bytes_write.sum,gpu__time_duration.sum \
      --csv --page raw --log-file $OUT/ncu_pm.csv $PY $GP/yld_pm_ncu.py > $OUT/ncu_pm.out 2>&1; echo "   rc=$? rows $(grep -c '"' $OUT/ncu_pm.csv)"
    tail -3 $OUT/ncu_pm.out | sed 's/^/   /'
    $PY $GP/yld_pm_an.py $OUT > $OUT/ypm_an.txt 2>&1; echo "== E1 an rc=$?"
    head -160 $OUT/ypm_an.txt
  else
    tail -20 $OUT/rl_build.log
  fi
fi

if [[ "$EXP" == *2* ]]; then
  ( cd $GP && nvcc -O3 -gencode arch=compute_90a,code=sm_90a -shared -Xcompiler -fPIC yld_k.cu -lcuda -o $OUT/yld_k.so > $OUT/yk_build.log 2>&1 )
  echo "== yld_k.so rc=$?"
  export YK_LIB=$OUT/yld_k.so
  if [ "$SMOKE" = 1 ]; then export YB_REPS=1 YB_NDEC=100 YS_SOLO_SECS=0.3 YS_BUDGET_S=120; fi
  echo "== E2 check $(date +%T)"
  timeout 300 $PY $GP/yld_slice.py --out $OUT --lib $GP/vp_Y.so --kind Y --check > $OUT/check_S.log 2>&1; echo "   rc=$?"
  grep -E "^check|Error|error|Traceback" $OUT/check_S.log | cut -c1-600 | sed 's/^/   /'
  NB=$(grep "^check" $OUT/check_S.log | grep -cE '"vp_vs_ref_bitwise": false|_bitwise": false|"forced_bad": [1-9]|"graph_forced_bad": [1-9]')
  NOK=$(grep -c "yb check done" $OUT/check_S.log)
  if [ "$NB" != 0 ] || [ "$NOK" != 1 ]; then
    echo "E2 CHECK FAIL (bad $NB, done $NOK) -> no E2 bench (pre-registered stop)"
  else
    echo "== E2 bench $(date +%T)"
    timeout 600 $PY $GP/yld_slice.py --out $OUT --lib $GP/vp_Y.so --kind Y > $OUT/bench_S.log 2>&1; echo "   rc=$? arms $(grep -c '^arm' $OUT/bench_S.log)"
    grep -E "Traceback|Error|== rep|ys done" $OUT/bench_S.log | head -8 | sed 's/^/   /'
    $PY $GP/yld_slice_an.py $OUT > $OUT/ys_an.txt 2>&1; echo "== E2 an rc=$?"
    cat $OUT/ys_an.txt | head -120
  fi
fi
kill $SMI 2>/dev/null
rm -rf $OUT/tmp $OUT/*.so
du -sh $OUT
echo "== done $(date -Is)"
