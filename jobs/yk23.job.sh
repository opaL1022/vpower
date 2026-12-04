#!/bin/bash
#SBATCH --partition=8gpus
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --exclude=25a-hgpn004,25a-hgpn007,25a-hgpn008,25a-hgpn009,25a-hgpn010,25a-hgpn036,25a-hgpn[101-177]
#SBATCH --time=00:07:00
#SBATCH --no-requeue
#SBATCH -J yk23
# G3 microbench M6-M8 (pd/MEASURE.md "G3 M6-M8"): src/pyhook43/mb_sm.py + sm_place.py + pace.py + vp_pace.cu, src/pd/yld_side.py +
# yld_place.py + yld_side_k.cu, staged in the private dir $G3 (700). Smoke run (--smoke 1) first; the full run only if it passes.
# The script runs its own smoke stage first (exit 8 if the pacing kernel does not work); from the shared $VP_DIR it only READS vp_gc.so.
# No set -e / -u (HPC rule).
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
G3="$VP_DIR/g3"
cd "$G3" || exit 1
OUT="$G3/yk23_${SLURM_JOB_ID}"; mkdir -p "$OUT/tmp"; chmod 700 "$OUT"
R=$(ls -d $HOME/q?ub/root); PY=$R/venv/sglang/bin/python3
export PATH=$R/venv/sglang/bin:/usr/local/cuda/bin:$PATH CUDA_HOME=/usr/local/cuda TMPDIR="$OUT/tmp"
export VP_GC_LIB=$VP_DIR/vp_gc.so VP_PACE_LIB=$OUT/vp_pace.so YS_LIB=$OUT/yld_side_k.so VP_BWA_CTRL_DIR=$G3 PYTHONPATH=$G3
NODE=$(hostname); echo "== node $NODE $(date -Is)"
md5sum $G3/*.py $G3/*.cu | sed 's/^/   /'
G=${CUDA_VISIBLE_DEVICES:-0}
RS=$(nvidia-smi -i $G --query-gpu=clocks_event_reasons.active --format=csv,noheader | head -1)
nvidia-smi -i $G --query-gpu=name,uuid,driver_version,temperature.gpu,power.draw,clocks.sm,clocks_event_reasons.active --format=csv,noheader
if [ $(( RS & 0x88 )) -ne 0 ]; then echo "HEALTH FAIL: clocks_event_reasons $RS has 0x8/0x80 (0x80 = HW power brake) -> exit 3"; exit 3; fi
nvcc -O3 -gencode arch=compute_90a,code=sm_90a -shared -Xcompiler -fPIC vp_pace.cu -o $OUT/vp_pace.so > $OUT/build.log 2>&1 || { tail -20 $OUT/build.log; exit 4; }
nvcc -O3 -gencode arch=compute_90a,code=sm_90a -shared -Xcompiler -fPIC yld_side_k.cu -o $OUT/yld_side_k.so >> $OUT/build.log 2>&1 || { tail -20 $OUT/build.log; exit 4; }
echo "== build ok $(date +%T)"
timeout 120 $PY $G3/mb_sm.py --smoke 1 --out $OUT/smoke > $OUT/smoke.log 2>&1; RC=$?; echo "== smoke rc=$RC $(date +%T)"
grep -E '^res|STOP|Traceback|Error' $OUT/smoke.log | cut -c1-600
[ $RC = 0 ] || exit 8
timeout 240 $PY $G3/mb_sm.py --out $OUT > $OUT/mb.log 2>&1; echo "== mb rc=$? $(date +%T)"
grep -E '^res|summary|SMOKE|Traceback|Error' $OUT/mb.log | cut -c1-400
