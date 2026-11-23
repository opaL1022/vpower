#!/bin/bash
#SBATCH --partition=dev
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --time=00:12:00
# vPower M3 (S5): GPC-interleaved vs GPC-aligned partitions, same SM counts (victim 32, aggressor 48).
# 8-SM group g<8 = GPC g TPC0-3; group 7+g = GPC g TPC4-7 (g=1..7) -- from the M2d smid map.
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
BIN="$VP_DIR/vp_probe"
cd "$VP_DIR" || exit 1
echo "== node $(hostname) gpu ${CUDA_VISIBLE_DEVICES:-?} $(date -Is)"
run() { tag=$1; shift; echo "== $tag $*"; timeout 200 "$BIN" --mode=matrix --n0=1 "$@" --victims=ffma,gemm --aggrs=none,hmma,gemm --rounds=2 --cell=6 --tag=$tag; echo "rc=$?"; }
run INTER --vgroups=1,2,3,4 --agroups=8,9,10,11,12,13
run ALIGN --vgroups=1,8,2,9 --agroups=3,10,4,11,5,12
echo "== done $(date -Is)"
