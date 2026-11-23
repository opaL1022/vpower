#!/bin/bash
#SBATCH --partition=dev
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:15:00
# vPower M4 (S1): transparent shim metering under MPS. Two tenant processes on GPC-aligned green contexts
# (A: GPC1-2 = groups 1,8,2,9; B: GPC3-5 = groups 3,10,4,11,5,12), controller logs NVML energy + shim stats.
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
cd "$VP_DIR" || exit 1
OUT="$VP_DIR/m4_$SLURM_JOB_ID"; mkdir -p "$OUT"
SHIM="$VP_DIR/vp_shim.so"
PCI=$(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader | head -1)
echo "== node $(hostname) pci $PCI $(date -Is)"
export CUDA_MPS_PIPE_DIRECTORY="$VP_DIR/mps_pipe.$SLURM_JOB_ID"
export CUDA_MPS_LOG_DIRECTORY="$VP_DIR/mps_log.$SLURM_JOB_ID"
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
timeout 20 nvidia-cuda-mps-control -d || echo "MPS start failed"
sleep 2
GA=1,8,2,9; GB=3,10,4,11,5,12; SECS=6
# phase <name> [noshim] <tenant:groups:kind> ...
phase() {
  local name=$1; shift; local pre="LD_PRELOAD=$SHIM"
  if [ "$1" = noshim ]; then pre=""; shift; fi
  rm -f /dev/shm/vp_A /dev/shm/vp_B
  ./vp_ctl --tenants=A,B --secs=$((SECS + 3)) --period_ms=10 --pci=$PCI --out=$OUT/$name.csv > $OUT/$name.ctl 2>&1 &
  local cp=$!; sleep 0.5
  for spec in "$@"; do
    IFS=: read t g k <<< "$spec"
    env VP_TENANT=$t $pre timeout 60 ./vp_tenant --groups=$g --kind=$k --secs=$SECS --tag=$t > $OUT/$name.$t.out 2>&1 &
  done
  wait
  echo "-- $name"; cat $OUT/$name.*.out | grep -E "TENANT|vp_shim\] tenant|error" ; grep CTL $OUT/$name.ctl
}
phase idle
phase ovh_noshim noshim B:$GB:gemmL2
phase ovh_shim B:$GB:gemmL2
phase soloA A:$GA:ffma
phase soloB_gemm B:$GB:gemm
phase soloB_hmma B:$GB:hmma
phase soloB_triad B:$GB:triad
phase AB_gemm A:$GA:ffma B:$GB:gemm
phase AB_hmma A:$GA:ffma B:$GB:hmma
phase AB_triad A:$GA:ffma B:$GB:triad
echo quit | timeout 20 nvidia-cuda-mps-control
rm -f /dev/shm/vp_A /dev/shm/vp_B
echo "== done $(date -Is)"
