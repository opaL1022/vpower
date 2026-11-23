#!/bin/bash
#SBATCH --partition=dev
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --time=00:10:00
# vPower M2d: per-SM map of the tensor-activity clock discount. Aggressor hmma on one 8-SM group at a time,
# victim ffma on every other SM; each victim block records smid + effective clock.
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
BIN="$VP_DIR/vp_probe"
cd "$VP_DIR" || exit 1
echo "== node $(hostname) gpu ${CUDA_VISIBLE_DEVICES:-?} $(date -Is)"
timeout 400 "$BIN" --mode=blockmap --secs=4
echo "rc=$?"
echo "== done $(date -Is)"
