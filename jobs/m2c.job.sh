#!/bin/bash
#SBATCH --partition=dev
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --time=00:10:00
# vPower M2c: is the tensor-activity clock discount node-dependent or configuration-dependent?
# Same discriminator on two named nodes (one that showed it, one that did not).
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
BIN="$VP_DIR/vp_probe"
cd "$VP_DIR" || exit 1
echo "== node $(hostname) gpu ${CUDA_VISIBLE_DEVICES:-?} $(date -Is)"
nvidia-smi --query-gpu=name,serial,vbios_version,driver_version,clocks.max.sm,temperature.gpu --format=csv,noheader
run() { tag=$1; shift; echo "== $tag $*"; timeout 120 "$BIN" --mode=matrix "$@" --rounds=2 --cell=6 --tag=$tag; echo "rc=$?"; }
run D16_64   --n0=16 --na=64 --victims=ffma --aggrs=none,hmma
run D8_64    --n0=8  --na=64 --victims=ffma --aggrs=none,hmma
run D8_64o1  --n0=8  --na=64 --aoff=1 --victims=ffma --aggrs=none,hmma
run S64      --n0=64 --victims=hmma,ffma --aggrs=none
run S132     --n0=132 --victims=hmma --aggrs=none
echo "== done $(date -Is)"
