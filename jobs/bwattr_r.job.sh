#!/bin/bash
#SBATCH --partition=8gpus
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=80G
#SBATCH --exclude=25a-hgpn004,25a-hgpn006,25a-hgpn007,25a-hgpn008,25a-hgpn009,25a-hgpn010,25a-hgpn016,25a-hgpn036,25a-hgpn[101-177]
#SBATCH --time=00:16:00
#SBATCH --no-requeue
# Bandwidth attribution of BWA pacing + direct-control microbench (docs/bandwidth-attribution-and-direct-control.md; single GPU).
# r set (12-08, docs section 5.4): 5-rep rerun of the T=2048 duty / SM-cap cells + same-node z set (3 reps) to test whether the
# 991230 vs 991278 T=2048 gap follows the node or the arm set. GPU state (clocks / power / throttle / temps) logged at start and end.
# BA_SMOKE=1 (sbatch --export=ALL,BA_SMOKE=1): short subset. No set -e / -u (HPC rule).
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
SRC="$VP_DIR/bwattr/src"
SMOKE="${BA_SMOKE:-0}"
OUT="$VP_DIR/bwattr/bar_${SLURM_JOB_ID}"; mkdir -p "$OUT/tmp" "$OUT/src"; chmod 700 "$OUT"
cp -p $SRC/bwattr.py $SRC/bwattr_k.cu $SRC/bwattr_nsys.py "$OUT/src/"; md5sum $OUT/src/* | sed 's/^/   /'
R=$(ls -d $HOME/q?ub/root); PY=$R/venv/sglang/bin/python3
export PATH=$R/venv/sglang/bin:/usr/local/cuda/bin:$PATH CUDA_HOME=/usr/local/cuda TMPDIR="$OUT/tmp"
export HF_HOME="$HOME/hfh" HF_HUB_OFFLINE=1 FLASHINFER_WORKSPACE_BASE=$R/flashinfer-cache TRITON_CACHE_DIR=$R/cache/triton
export DG_JIT_CACHE_DIR="$VP_DIR/dgcache" SGLANG_MOE_CONFIG_DIR=$VP_DIR/moecfg_tuned
export BA_SMOKE=$SMOKE BA_LIB=$OUT/bwattr_k.so VP_GC_LIB=$VP_DIR/vp_gc.so BA_NCU_JSON=$OUT/ncu_units.json
G=${CUDA_VISIBLE_DEVICES:-0}
RS=$(nvidia-smi -i $G --query-gpu=clocks_event_reasons.active --format=csv,noheader | head -1)
echo "== node $(hostname) $(date -Is) smoke $SMOKE reasons $RS"
nvidia-smi -i $G -q -d CLOCK,POWER,PERFORMANCE,TEMPERATURE,ECC > $OUT/smi_start.txt 2>&1; nvidia-smi -i $G --query-gpu=serial,uuid,pci.bus_id,vbios_version,driver_version,clocks.max.sm,power.limit,enforced.power.limit,temperature.gpu --format=csv | sed "s/^/   /"
if [ $(( RS & 0x88 )) -ne 0 ]; then echo "HEALTH FAIL: clocks_event_reasons $RS -> exit 3"; exit 3; fi
cd $OUT/src
nvcc -O3 -gencode arch=compute_90a,code=sm_90a -shared -Xcompiler -fPIC bwattr_k.cu -o $OUT/bwattr_k.so > $OUT/build.log 2>&1 || { tail -10 $OUT/build.log; exit 4; }
cp -p $VP_DIR/bwattr/ba0_991230/ncu_units.json $OUT/ncu_units.json || exit 5   # z set: reuse the 991230 ncu bytes (same kernels)
for SET in r z; do
  case $SET in r) REPS=5; BUD=330;; z) REPS=3; BUD=240;; esac
  echo "== main $SET $(date +%T)"
  BA_ARMSET=$SET BA_REPS=$REPS BA_BUDGET_S=$BUD BA_OUTSUB=$SET timeout 420 $PY bwattr.py --mode main --out $OUT/$SET > $OUT/main_$SET.log 2>&1
  RC=$?; echo "   rc=$RC arms $(grep -c '"kind": "arm"' $OUT/$SET/ba_main.jsonl 2>/dev/null)"
  grep -E "^STOP|green context|rep [0-9]|budget|Traceback|Error" $OUT/main_$SET.log | cut -c1-300 | sed 's/^/   /' | head -30
  [ $RC -ne 0 ] && { tail -30 $OUT/main_$SET.log | cut -c1-300; exit 6; }
  nvidia-smi -i $G -q -d CLOCK,POWER,PERFORMANCE,TEMPERATURE > $OUT/smi_after_$SET.txt 2>&1
done
echo "== done $(date -Is)"; du -sh $OUT
