#!/bin/bash
#SBATCH --partition=dev
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --time=00:15:00
# vPower M2b: where is the tensor-discount threshold (32 -> 64 aggressor SMs), and is it chip-wide SM count
# or placement (aggressor near / far from the victim's 8-SM group)? Victim ffma on 8 SMs (group 0).
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
BIN="$VP_DIR/vp_probe"
cd "$VP_DIR" || exit 1
echo "== node $(hostname) gpu ${CUDA_VISIBLE_DEVICES:-?} $(date -Is)"
for k in 32 40 48 56 64 96 112; do
  echo "== count: aggressor hmma on $k SMs right after victim"
  timeout 120 "$BIN" --mode=matrix --n0=8 --na=$k --victims=ffma --aggrs=none,hmma --rounds=2 --cell=6 --tag=N$k
  echo "rc=$?"
done
for off in 0 5 10; do
  echo "== placement: aggressor hmma on 32 SMs, offset $off groups"
  timeout 120 "$BIN" --mode=matrix --n0=8 --na=32 --aoff=$off --victims=ffma --aggrs=none,hmma --rounds=2 --cell=6 --tag=P$off
  echo "rc=$?"
done
echo "== done $(date -Is)"
