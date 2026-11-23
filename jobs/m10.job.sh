#!/bin/bash
#SBATCH --partition=dev
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:15:00
# vPower M10: (1) per-GPC memory bandwidth ceiling -- same SM count spread over different numbers of GPCs
# (8-SM group g<8 = GPC g TPC0-3, 7+g = GPC g TPC4-7), triad and GEMV b=32, 2 shuffled rounds;
# (2) HBM temperature vs sw thermal onset -- 20 s FFMA+GEMM heat-up with GPU and memory temperature logged.
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
cd "$VP_DIR" || exit 1
OUT="$VP_DIR/m10_$SLURM_JOB_ID"; mkdir -p "$OUT"
SHIM="$VP_DIR/vp_shim3.so"; TEN="$VP_DIR/vp_tenant2"; CTL="$VP_DIR/vp_ctl3"
export VP_PROBE_PTX="$VP_DIR/vp_probes.ptx" VP_PROBE_MS=100
PCI=$(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader | head -1)
echo "== node $(hostname) pci $PCI $(date -Is)"
nvidia-smi --query-gpu=temperature.gpu,temperature.memory,clocks_event_reasons.active --format=csv
export CUDA_MPS_PIPE_DIRECTORY="$VP_DIR/mps_pipe.$SLURM_JOB_ID"
export CUDA_MPS_LOG_DIRECTORY="$VP_DIR/mps_log.$SLURM_JOB_ID"
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
timeout 20 nvidia-cuda-mps-control -d || echo "MPS start failed"
sleep 2
# phase <name> <secs> <tenant:VP_GROUPS|all:kind> ...
phase() {
  local name=$1 secs=$2; shift 2
  rm -f /dev/shm/vp_A /dev/shm/vp_B
  $CTL --tenants=A,B --secs=$((secs + 3)) --period_ms=10 --pci=$PCI --out=$OUT/$name.csv --policy=none > $OUT/$name.ctl 2>&1 &
  sleep 0.5
  for spec in "$@"; do
    IFS=: read t vg k <<< "$spec"
    if [ "$vg" = all ]; then E="VP_TENANT=$t"; else E="VP_TENANT=$t VP_GROUPS=$vg"; fi
    env $E LD_PRELOAD=$SHIM timeout 90 $TEN --groups=native --kind=$k --secs=$secs --tag=$t > $OUT/$name.$t.out 2>&1 &
  done
  wait
  echo "-- $name"; grep -h -E "TENANT|error|rror" $OUT/$name.*.out
}
declare -A G=( [g8_1h]=1 [g16_1g]=1,8 [g16_2h]=1,2 [g32_2g]=1,8,2,9 [g32_4h]=1,2,3,4 [g48_3g]=1,8,2,9,3,10 [g48_6h]=1,2,3,4,5,6 \
               [g64_4g]=1,8,2,9,3,10,4,11 [g64_8h]=0,1,2,3,4,5,6,7 [full]=all )
for p in triad:g64_4g_r0 triad:g64_8h_r0 triad:full_r0 triad:g32_4h_r0 triad:g32_2g_r0 triad:g16_1g_r0 triad:g48_3g_r0 triad:g16_2h_r0 triad:g48_6h_r0 triad:g8_1h_r0 triad:g64_8h_r1 triad:full_r1 triad:g48_6h_r1 triad:g64_4g_r1 triad:g48_3g_r1 triad:g16_1g_r1 triad:g32_4h_r1 triad:g8_1h_r1 triad:g32_2g_r1 triad:g16_2h_r1 gemv32:g16_1g_r0 gemv32:g64_8h_r0 gemv32:g64_4g_r0 gemv32:g32_2g_r0 gemv32:g16_2h_r0 gemv32:g48_3g_r0 gemv32:g8_1h_r0 gemv32:full_r0 gemv32:g32_4h_r0 gemv32:g48_6h_r0 gemv32:g8_1h_r1 gemv32:g64_4g_r1 gemv32:g16_1g_r1 gemv32:g48_3g_r1 gemv32:g32_2g_r1 gemv32:g32_4h_r1 gemv32:g64_8h_r1 gemv32:g48_6h_r1 gemv32:full_r1 gemv32:g16_2h_r1; do
  k=${p%%:*}; c=${p#*:}; base=${c%_r*}
  phase BW_${k}_$c 4 A:${G[$base]}:$k
done
phase HEAT 20 A:1,8,2,9:ffma B:3,10,4,11,5,12:gemm
phase COOL 10
echo quit | timeout 20 nvidia-cuda-mps-control
rm -f /dev/shm/vp_A /dev/shm/vp_B
echo "== done $(date -Is)"
