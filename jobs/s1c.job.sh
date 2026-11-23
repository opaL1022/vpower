#!/bin/bash
#SBATCH --partition=dev
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --time=00:05:00
# vPower S1c: is a CUDA graph launched through the vGPU confined to the slice? shim5 (no init/probe/redirect during
# capture). smid kernel captured into a graph, replayed: no shim (expect 132 SMs) vs VP_GROUPS=1,8,2,9 (expect 32),
# plus the same kernel without a graph under the shim as reference. Single process (no MPS) -> physical smid.
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
cd "$VP_DIR" || exit 1
SHIM="$VP_DIR/vp_shim5.so"
export VP_PROBE_PTX="$VP_DIR/vp_probes.ptx"
echo "== node $(hostname) $(date -Is)"
f() { sed -E 's/list=([0-9;]{0,90})[0-9;]*/list=\1.../'; }
echo "-- graph, no shim";        ./vp_tenant5 --groups=native --kind=graphsmid --secs=1 --tag=G 2>&1 | grep -E "SMIDS|rror" | f
echo "-- graph, vGPU 1,8,2,9";   env VP_TENANT=G VP_GROUPS=1,8,2,9 LD_PRELOAD=$SHIM ./vp_tenant5 --groups=native --kind=graphsmid --secs=1 --tag=G 2>&1 | grep -E "SMIDS|rror|vGPU" | f
echo "-- no graph, vGPU 1,8,2,9"; env VP_TENANT=G VP_GROUPS=1,8,2,9 LD_PRELOAD=$SHIM ./vp_tenant5 --groups=native --kind=smid --secs=1 --tag=G 2>&1 | grep -E "SMIDS|rror" | f
rm -f /dev/shm/vp_G
echo "== done"
