#!/bin/bash
#SBATCH --partition=dev
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --time=00:15:00
# vPower Q1 (for the qwen stack): (1) DeepGEMM decode-MoE masked grouped GEMM at set_num_sms(64): hardware placement
# vs GPC-spread vs GPC-concentrated green contexts, full GPU as reference, tokens/expert 8 and 32; (2) where the
# hardware puts grids of 32..120 blocks (1 block/SM) across the 8 GPCs.
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
cd "$VP_DIR" || exit 1
R=$(ls -d $HOME/q?ub/root); PY=$R/venv/sglang/bin/python3
export PATH=$R/venv/sglang/bin:/usr/local/cuda/bin:$PATH CUDA_HOME=/usr/local/cuda
export VP_GC_LIB="$VP_DIR/vp_gc2.so" DG_JIT_CACHE_DIR="$VP_DIR/dgcache"
mkdir -p "$DG_JIT_CACHE_DIR"
echo "== node $(hostname) $(date -Is)"
for t in 8 32; do
  echo "-- tokens/expert $t"
  timeout 600 $PY vp_qwen_moe.py --tpe=$t --rounds=3 2>&1 | grep -E "QMOE|GRID|qmoe|Error|error" | tail -25
done
echo "== done $(date -Is)"
