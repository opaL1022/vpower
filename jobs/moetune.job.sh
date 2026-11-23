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
# fused_moe tuning (SGLang v0.5.19 tuning_fused_moe_triton_sep.py via src/pd/moetune/tune_moe.py): one job = list of M.
# env: MS="16 32"  TOPK=<dir with topk_ids_*.pt>  UPTMA=1 (search up TMA)  MOUT=<results dir>
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
cd "$VP_DIR" || exit 1
R=$(ls -d $HOME/q?ub/root); PY=$R/venv/sglang/bin/python3
OUT="$VP_DIR/mt_${SLURM_JOB_ID}${SUBID:-}"; mkdir -p "$OUT/tmp"
export PATH=$R/venv/sglang/bin:/usr/local/cuda/bin:$PATH CUDA_HOME=/usr/local/cuda TMPDIR="$OUT/tmp"
export HF_HOME="$HOME/hfh" HF_HUB_OFFLINE=1 TRITON_CACHE_DIR=$VP_DIR/triton-cache-moetune VP_GC_LIB=$VP_DIR/vp_gc.so
M=/work/$USER/models/Qwen3-30B-A3B-Instruct-2507-FP8
echo "== node $(hostname) $(date -Is) MS=$MS up_tma=${UPTMA:-0} triton $($PY -c 'import triton; print(triton.__version__)')"
RS=$(nvidia-smi -i ${CUDA_VISIBLE_DEVICES:-0} --query-gpu=clocks_event_reasons.active --format=csv,noheader | head -1)
nvidia-smi -i ${CUDA_VISIBLE_DEVICES:-0} --query-gpu=name,temperature.gpu,power.draw,clocks.sm,clocks_event_reasons.active --format=csv,noheader
if [ $(( RS & 0x88 )) -ne 0 ]; then echo "HW power brake / slowdown on idle GPU -> exit 3"; exit 3; fi
UT=""; [ "${UPTMA:-0}" = 1 ] && UT="--up-tma"
timeout ${TTO:-1650} $PY $VP_DIR/pd/moetune/tune_moe.py --tuner-dir $VP_DIR/sgsrc/sglang/benchmark/kernels/fused_moe_triton \
  --model $M --topk-ids-dir $TOPK --out ${MOUT:-$VP_DIR/moetune_res} --M $MS $UT ${TUNEARGS} > $OUT/tune.log 2>&1
echo "   rc=$?"; grep -E "model config|search space|^M=|Error|Traceback" $OUT/tune.log | cut -c1-300 | sed 's/^/   /'
echo "== done $(date -Is)"
