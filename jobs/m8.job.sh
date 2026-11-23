#!/bin/bash
#SBATCH --partition=dev
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:12:00
# vPower M8: transparent vGPU. An unmodified app (plain stream, grids sized by the reported SM count) runs under
# the shim with VP_GROUPS; check (a) reported SMs, (b) blocks confined to the slice, (c) cuBLAS confined,
# (d) per-launch overhead of redirect + event chaining, (e) GPC-aligned vs interleaved isolation between two apps.
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
cd "$VP_DIR" || exit 1
OUT="$VP_DIR/m8_$SLURM_JOB_ID"; mkdir -p "$OUT"
SHIM="$VP_DIR/vp_shim.so"
export VP_PROBE_PTX="$VP_DIR/vp_probes.ptx" VP_PROBE_MS=100
PCI=$(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader | head -1)
echo "== node $(hostname) pci $PCI $(date -Is)"
export CUDA_MPS_PIPE_DIRECTORY="$VP_DIR/mps_pipe.$SLURM_JOB_ID"
export CUDA_MPS_LOG_DIRECTORY="$VP_DIR/mps_log.$SLURM_JOB_ID"
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
timeout 20 nvidia-cuda-mps-control -d || echo "MPS start failed"
sleep 2
GA=1,8,2,9; GB=3,10,4,11,5,12; IA=1,2,3,4; IB=8,9,10,11,12,13; SECS=5
# run <name> <tenant>:<VP_GROUPS or ->:<app groups>:<kind> ...   (VP_GROUPS '-' = no vGPU; app groups 'native' = unmodified)
run() {
  local name=$1; shift
  rm -f /dev/shm/vp_A /dev/shm/vp_B
  for spec in "$@"; do
    IFS=: read t vg ag k <<< "$spec"
    if [ "$vg" = "-" ]; then E="VP_TENANT=$t"; else E="VP_TENANT=$t VP_GROUPS=$vg"; fi
    if [ "$t" = "X" ]; then E=""; fi   # tenant X: no shim at all
    if [ -n "$E" ]; then env $E LD_PRELOAD=$SHIM timeout 60 ./vp_tenant --groups=$ag --kind=$k --secs=$SECS --tag=$t > $OUT/$name.$t.out 2>&1 &
    else timeout 60 ./vp_tenant --groups=$ag --kind=$k --secs=$SECS --tag=$t > $OUT/$name.$t.out 2>&1 & fi
  done
  wait
  echo "-- $name"; grep -h -E "\[tenant\]|SMIDS|TENANT|vGPU|error|rror" $OUT/$name.*.out | cut -c1-400
}
run smid_noshim       X:-:native:smid
run smid_vgpuA        A:$GA:native:smid
run smid_vgpuB        B:$GB:native:smid
run gemm_green        B:-:$GB:gemm
run gemm_vgpu         B:$GB:native:gemm
run ffma_green        A:-:$GA:ffma
run ffma_vgpu         A:$GA:native:ffma
run L2_green          B:-:$GB:gemmL2
run L2_vgpu           B:$GB:native:gemmL2
run soloA_vgpu        A:$GA:native:ffma
run aligned_hmma      A:$GA:native:ffma B:$GB:native:hmma
run interleaved_solo  A:$IA:native:ffma
run interleaved_hmma  A:$IA:native:ffma B:$IB:native:hmma
echo quit | timeout 20 nvidia-cuda-mps-control
rm -f /dev/shm/vp_A /dev/shm/vp_B
echo "== done $(date -Is)"
