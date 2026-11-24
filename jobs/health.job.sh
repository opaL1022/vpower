#!/bin/bash
#SBATCH --partition=8gpus
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --time=00:05:00
#SBATCH --no-requeue
# Standalone per-GPU health probe (health2.py: idle GEMM + 60 s sustained GEMM SM-clock median); calibration only.
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"; cd "$VP_DIR" || exit 1
R=$(ls -d $HOME/q?ub/root); PY=$R/venv/sglang/bin/python3
export CUDA_DEVICE_ORDER=PCI_BUS_ID
echo "== node $(hostname) $(date -Is)"
$PY $VP_DIR/pd/health2.py | sed "s/^/   HEALTH2 $(hostname) /"
