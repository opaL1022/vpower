#!/bin/bash
#SBATCH --partition=dev
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --time=00:20:00
# vPower M2: (A) does the tensor-activity clock discount scale with the number of SMs running tensor work,
# and is it the same for mma.sync (hmma) and wgmma (cuBLAS)? (B) L2-resident GEMM as a power-cap aggressor
# with little DRAM traffic. (C) S1 groundwork: each kernel alone (132 SMs and 64 SMs): power, NVML vs real clock.
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
BIN="$VP_DIR/vp_probe"
cd "$VP_DIR" || exit 1
echo "== node $(hostname) gpu ${CUDA_VISIBLE_DEVICES:-?} $(date -Is)"
nvidia-smi --query-gpu=name,power.limit,temperature.gpu --format=csv,noheader
for k in 8 32 64 112; do
  echo "== A: victim ffma on 16 SMs, aggressor on $k SMs"
  timeout 240 "$BIN" --mode=matrix --n0=16 --na=$k --victims=ffma --aggrs=none,hmma,gemmL2,gemm --rounds=2 --cell=8 --tag=A$k
done
echo "== B: 64/68, gemmL2 vs hmma aggressor"
timeout 240 "$BIN" --mode=matrix --n0=64 --victims=ffma,triad --aggrs=none,gemmL2,hmma --rounds=2 --cell=8 --tag=B
echo "== C: solo"
timeout 200 "$BIN" --mode=matrix --n0=132 --victims=ffma,hmma,triad,gemm,gemmL2 --aggrs=none --rounds=1 --cell=8 --tag=C132
timeout 200 "$BIN" --mode=matrix --n0=64 --victims=ffma,hmma,triad,gemm,gemmL2 --aggrs=none --rounds=1 --cell=8 --tag=C64
echo "== done $(date -Is)"
