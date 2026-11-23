#!/bin/bash
#SBATCH --partition=dev
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --time=00:05:00
# vPower M0b (redo): do two processes on disjoint green-context partitions run concurrently?
# Fixed-work FFMA kernel: alone vs together, without and with MPS.
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
BIN="$VP_DIR/vp_probe"
cd "$VP_DIR" || exit 1
echo "== node $(hostname) $(date -Is)"
pair() {
  timeout 60 "$BIN" --mode=mpscheck --n0=64 --part=0 --secs=4 &
  timeout 60 "$BIN" --mode=mpscheck --n0=64 --part=1 --secs=4 &
  wait
}
echo "== alone part0";  timeout 60 "$BIN" --mode=mpscheck --n0=64 --part=0 --secs=4
echo "== alone part1";  timeout 60 "$BIN" --mode=mpscheck --n0=64 --part=1 --secs=4
echo "== pair, no MPS"; pair
export CUDA_MPS_PIPE_DIRECTORY="$VP_DIR/mps_pipe.$SLURM_JOB_ID"
export CUDA_MPS_LOG_DIRECTORY="$VP_DIR/mps_log.$SLURM_JOB_ID"
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
timeout 20 nvidia-cuda-mps-control -d || echo "MPS start failed"
sleep 2
echo "== alone part0, MPS"; timeout 60 "$BIN" --mode=mpscheck --n0=64 --part=0 --secs=4
echo "== pair, MPS"; pair
echo quit | timeout 20 nvidia-cuda-mps-control
echo "== done $(date -Is)"
