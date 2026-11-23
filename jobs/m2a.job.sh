#!/bin/bash
#SBATCH --partition=dev
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --time=00:15:00
# vPower M2a (redo of M2 part A): tensor-activity clock discount vs number of SMs running tensor work;
# mma.sync (hmma) vs wgmma (cuBLAS gemmL2 / gemm). Victim ffma on 16 SMs.
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
BIN="$VP_DIR/vp_probe"
cd "$VP_DIR" || exit 1
echo "== node $(hostname) gpu ${CUDA_VISIBLE_DEVICES:-?} $(date -Is)"
for k in 8 32 64 112; do
  echo "== A: victim ffma on 16 SMs, aggressor on $k SMs"
  timeout 240 "$BIN" --mode=matrix --n0=16 --na=$k --victims=ffma --aggrs=none,hmma,gemmL2,gemm --rounds=2 --cell=8 --tag=A$k
  echo "rc=$?"
done
echo "== done $(date -Is)"
