#!/bin/bash
#SBATCH --partition=dev
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --time=00:20:00
# vPower M0+M1: green-context split check, MPS overlap check, power-interference matrix.
# VP_DIR = private dir holding vp_probe (set by the caller; never under /tmp or /project).
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
BIN="$VP_DIR/vp_probe"
[ -x "$BIN" ] || { echo "missing $BIN"; exit 1; }
cd "$VP_DIR" || exit 1
echo "== node $(hostname)  gpu ${CUDA_VISIBLE_DEVICES:-?}  $(date -Is)"
nvidia-smi --query-gpu=name,driver_version,power.limit,compute_mode,temperature.gpu --format=csv

echo "== M0a split 64 / rest"
timeout 120 "$BIN" --mode=split --n0=64
echo "== M0a split 16 / rest"
timeout 120 "$BIN" --mode=split --n0=16

echo "== M0b no-MPS: two processes, disjoint partitions, 4 s kernel each"
timeout 60 "$BIN" --mode=mpscheck --n0=64 --part=0 --secs=4 &
timeout 60 "$BIN" --mode=mpscheck --n0=64 --part=1 --secs=4 &
wait

echo "== M0c MPS: same, under a private MPS daemon"
export CUDA_MPS_PIPE_DIRECTORY="$VP_DIR/mps_pipe.$SLURM_JOB_ID"
export CUDA_MPS_LOG_DIRECTORY="$VP_DIR/mps_log.$SLURM_JOB_ID"
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
if timeout 20 nvidia-cuda-mps-control -d; then
  sleep 2
  timeout 60 "$BIN" --mode=mpscheck --n0=64 --part=0 --secs=4 &
  timeout 60 "$BIN" --mode=mpscheck --n0=64 --part=1 --secs=4 &
  wait
  echo quit | timeout 20 nvidia-cuda-mps-control
  sleep 2
  echo "-- MPS control log tail"; tail -5 "$CUDA_MPS_LOG_DIRECTORY/control.log" 2>/dev/null
else
  echo "MPS daemon failed to start (rc=$?)"
fi
unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY

echo "== M1 matrix: victim part0=64 SMs, aggressor = rest; 2 rounds x 19 cells x (2 s warm + 8 s)"
timeout 600 "$BIN" --mode=matrix --n0=64 --rounds=2 --cell=8
echo "== done $(date -Is)"
nvidia-smi --query-gpu=temperature.gpu,power.draw --format=csv
