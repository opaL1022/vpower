#!/bin/bash
#SBATCH --partition=dev
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --time=00:25:00
# vPower M0b+M1b: (1) is cuBLAS confined by green contexts (GEMM time vs SM count)?
# (2) fixed-work concurrency check without / with MPS; (3) interference matrix with a memory-free
# high-power aggressor (hmma) and in-kernel effective clock of the victim.
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
BIN="$VP_DIR/vp_probe"
cd "$VP_DIR" || exit 1
echo "== node $(hostname) gpu ${CUDA_VISIBLE_DEVICES:-?} $(date -Is)"
nvidia-smi --query-gpu=name,power.limit,temperature.gpu --format=csv,noheader
echo "== gemmscale"; timeout 120 "$BIN" --mode=gemmscale --n0=16; timeout 120 "$BIN" --mode=gemmscale --n0=64
pair() {
  timeout 60 "$BIN" --mode=mpscheck --n0=64 --part=0 --secs=4 &
  timeout 60 "$BIN" --mode=mpscheck --n0=64 --part=1 --secs=4 &
  wait
}
echo "== M0b alone part0"; timeout 60 "$BIN" --mode=mpscheck --n0=64 --part=0 --secs=4
echo "== M0b pair, no MPS"; pair
export CUDA_MPS_PIPE_DIRECTORY="$VP_DIR/mps_pipe.$SLURM_JOB_ID"
export CUDA_MPS_LOG_DIRECTORY="$VP_DIR/mps_log.$SLURM_JOB_ID"
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
timeout 20 nvidia-cuda-mps-control -d || echo "MPS start failed"
sleep 2
echo "== M0b pair, MPS"; pair
echo quit | timeout 20 nvidia-cuda-mps-control
sleep 2
unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY
echo "== M1b matrix (5 victims x 6 aggressors, 2 rounds)"
timeout 900 "$BIN" --mode=matrix --n0=64 --rounds=2 --cell=8
echo "== done $(date -Is)"
