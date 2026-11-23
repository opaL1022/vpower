#!/bin/bash
#SBATCH --partition=dev
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:15:00
# vPower M5 (S2/S3): controller gates the BE tenant (B: cuBLAS GEMM on GPC3-5) to protect the LT tenant
# (A on GPC1-2: ffma = clock-sensitive, triad = clock-insensitive / bandwidth-bound). GPC-aligned, MPS.
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
cd "$VP_DIR" || exit 1
OUT="$VP_DIR/m5_$SLURM_JOB_ID"; mkdir -p "$OUT"
SHIM="$VP_DIR/vp_shim.so"
PCI=$(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader | head -1)
echo "== node $(hostname) pci $PCI $(date -Is)"
export CUDA_MPS_PIPE_DIRECTORY="$VP_DIR/mps_pipe.$SLURM_JOB_ID"
export CUDA_MPS_LOG_DIRECTORY="$VP_DIR/mps_log.$SLURM_JOB_ID"
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
timeout 20 nvidia-cuda-mps-control -d || echo "MPS start failed"
sleep 2
GA=1,8,2,9; GB=3,10,4,11,5,12; SECS=6
JBE=1.555   # S1 table (job 638792): cuBLAS 8192^3 GEMM on 48 SMs, dynamic J per launch
SENS="_Z6k_ffmaPfi:1,_Z7k_triadP6float4PKS_S2_mf:0"
# phase <name> "<ctl policy args>" <tenant:groups:kind> ...
phase() {
  local name=$1 pol=$2; shift 2
  rm -f /dev/shm/vp_A /dev/shm/vp_B
  ./vp_ctl --tenants=A,B --secs=$((SECS + 3)) --period_ms=5 --pci=$PCI --out=$OUT/$name.csv --lt=A --be=B --jbe=$JBE --sens=$SENS $pol > $OUT/$name.ctl 2>&1 &
  sleep 0.5
  for spec in "$@"; do
    IFS=: read t g k <<< "$spec"
    env VP_TENANT=$t LD_PRELOAD=$SHIM timeout 60 ./vp_tenant --groups=$g --kind=$k --secs=$SECS --tag=$t > $OUT/$name.$t.out 2>&1 &
  done
  wait
  echo "-- $name"; grep -h TENANT $OUT/$name.*.out; grep -h CTLPOL $OUT/$name.ctl
}
phase idle "--policy=none"
for ak in ffma triad; do
  phase solo_$ak "--policy=none" A:$GA:$ak
  phase ${ak}_none "--policy=none" A:$GA:$ak B:$GB:gemm
  for bw in 400 250 150; do phase ${ak}_s2_$bw "--policy=s2 --budget_w=$bw" A:$GA:$ak B:$GB:gemm; done
  phase ${ak}_s3_150 "--policy=s3 --budget_w=150" A:$GA:$ak B:$GB:gemm
done
phase soloB "--policy=none" B:$GB:gemm
echo quit | timeout 20 nvidia-cuda-mps-control
rm -f /dev/shm/vp_A /dev/shm/vp_B
echo "== done $(date -Is)"
