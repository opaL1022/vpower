#!/bin/bash
#SBATCH --partition=dev
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:15:00
# vPower M7b: pacing vs pause on nodes that showed clock dips; full clocks_event_reasons bitmask logged
# timestamps in the ffma tenant (does a slow iteration run slow, or start late?). GPC-aligned, MPS.
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
cd "$VP_DIR" || exit 1
OUT="$VP_DIR/m7_$SLURM_JOB_ID"; mkdir -p "$OUT"
SHIM="$VP_DIR/vp_shim.so"
export VP_PROBE_PTX="$VP_DIR/vp_probes.ptx" VP_BWPROBE=1 VP_PROBE_MS=10
PCI=$(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader | head -1)
echo "== node $(hostname) pci $PCI $(date -Is)"
export CUDA_MPS_PIPE_DIRECTORY="$VP_DIR/mps_pipe.$SLURM_JOB_ID"
export CUDA_MPS_LOG_DIRECTORY="$VP_DIR/mps_log.$SLURM_JOB_ID"
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
timeout 20 nvidia-cuda-mps-control -d || echo "MPS start failed"
sleep 2
GA=1,8,2,9; GB=3,10,4,11,5,12; SECS=6
JBE=1.555
SENS="_Z6k_ffmaPfi:1,_Z7k_triadP6float4PKS_S2_mf:2"
# phase <name> "<ctl args>" <tenant:groups:kind> ...   (tenant A always dumps per-iteration latency)
phase() {
  local name=$1 pol=$2; shift 2
  rm -f /dev/shm/vp_A /dev/shm/vp_B
  ./vp_ctl --tenants=A,B --secs=$((SECS + 3)) --period_ms=5 --pci=$PCI --out=$OUT/$name.csv --lt=A --be=B --jbe=$JBE --sens=$SENS $pol > $OUT/$name.ctl 2>&1 &
  sleep 0.5
  for spec in "$@"; do
    IFS=: read t g k <<< "$spec"
    env VP_TENANT=$t LD_PRELOAD=$SHIM timeout 60 ./vp_tenant --groups=$g --kind=$k --secs=$SECS --tag=$t --dump=$OUT/$name.$t.lat > $OUT/$name.$t.out 2>&1 &
  done
  wait
  echo "-- $name"; grep -h -E "TENANT|bw probe|error" $OUT/$name.*.out; grep -h -E "CTLPOL|CTL,A" $OUT/$name.ctl | cut -c1-160
}
phase solo_A_ffma "--policy=none" A:$GA:ffma
phase solo_A_triad "--policy=none" A:$GA:triad
phase solo_B_gemm "--policy=none" B:$GB:gemm
EFF_REF=$(grep -h "CTL,A" $OUT/solo_A_ffma.ctl | sed -n 's/.*eff_avg=\([0-9.]*\).*/\1/p')
BW_REF=$(grep -h "CTL,A" $OUT/solo_A_triad.ctl | sed -n 's/.*bw_avg=\([0-9.]*\).*/\1/p')
echo "== refs: eff_ref=$EFF_REF bw_ref=$BW_REF"
FB="--eff_ref=$EFF_REF --bw_ref=$BW_REF --delta=0.01 --aimd_ms=50"
phase none "--policy=none" A:$GA:ffma B:$GB:gemm
phase s2_400 "--policy=s2 --budget_w=400" A:$GA:ffma B:$GB:gemm
phase s2p_400_r1 "--policy=s2p --budget_w=400" A:$GA:ffma B:$GB:gemm
phase s2p_400_r2 "--policy=s2p --budget_w=400" A:$GA:ffma B:$GB:gemm
phase s2_250 "--policy=s2 --budget_w=250" A:$GA:ffma B:$GB:gemm
phase s2p_250 "--policy=s2p --budget_w=250" A:$GA:ffma B:$GB:gemm
phase fb "--policy=fb --budget_w=600 $FB" A:$GA:ffma B:$GB:gemm
phase fbp "--policy=fbp --budget_w=600 $FB" A:$GA:ffma B:$GB:gemm
phase triad_none "--policy=none" A:$GA:triad B:$GB:gemm
phase triad_fb "--policy=fb --budget_w=600 $FB" A:$GA:triad B:$GB:gemm
phase triad_fbp "--policy=fbp --budget_w=600 $FB" A:$GA:triad B:$GB:gemm
echo quit | timeout 20 nvidia-cuda-mps-control
rm -f /dev/shm/vp_A /dev/shm/vp_B
echo "== done $(date -Is)"
