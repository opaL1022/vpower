#!/bin/bash
#SBATCH --partition=dev
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:15:00
# vPower M9 (transparent vGPU, shim3, ctl2 with temperature; all tenants are unmodified apps placed by VP_GROUPS):
#  A: thermal vs policy -- none / pause 400 W / pace 400 W, 3 rounds in shuffled order (FFMA LT on GPC1-2, GEMM BE on GPC3-5)
#  B: same-GPU PD microbench -- decode-like GEMV (b=32/128, 128 MB weights) on 32 SMs vs prefill-like GEMM on 80 SMs,
#     GPC-aligned vs interleaved placement, solo and co-located, 2 rounds in shuffled order.
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
cd "$VP_DIR" || exit 1
OUT="$VP_DIR/m9_$SLURM_JOB_ID"; mkdir -p "$OUT"
SHIM="$VP_DIR/vp_shim3.so"; TEN="$VP_DIR/vp_tenant2"; CTL="$VP_DIR/vp_ctl2"
export VP_PROBE_PTX="$VP_DIR/vp_probes.ptx" VP_BWPROBE=1 VP_PROBE_MS=100
PCI=$(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader | head -1)
echo "== node $(hostname) pci $PCI $(date -Is)"
export CUDA_MPS_PIPE_DIRECTORY="$VP_DIR/mps_pipe.$SLURM_JOB_ID"
export CUDA_MPS_LOG_DIRECTORY="$VP_DIR/mps_log.$SLURM_JOB_ID"
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
timeout 20 nvidia-cuda-mps-control -d || echo "MPS start failed"
sleep 2
SECS=6
# phase <name> "<ctl args>" <tenant:VP_GROUPS:kind> ...
phase() {
  local name=$1 pol=$2; shift 2
  rm -f /dev/shm/vp_A /dev/shm/vp_B
  $CTL --tenants=A,B --secs=$((SECS + 3)) --period_ms=5 --pci=$PCI --out=$OUT/$name.csv --lt=A --be=B --jbe=1.555 --sens=k_ffma:1 $pol > $OUT/$name.ctl 2>&1 &
  sleep 0.5
  for spec in "$@"; do
    IFS=: read t vg k <<< "$spec"
    env VP_TENANT=$t VP_GROUPS=$vg LD_PRELOAD=$SHIM timeout 60 $TEN --groups=native --kind=$k --secs=$SECS --tag=$t --dump=$OUT/$name.$t.lat > $OUT/$name.$t.out 2>&1 &
  done
  wait
  echo "-- $name"; grep -h -E "TENANT|error|rror|stay in" $OUT/$name.*.out
}
GA=1,8,2,9; GB=3,10,4,11,5,12
for p in none_r0 s2_400_r0 s2p_400_r0 s2p_400_r1 s2_400_r1 none_r1 none_r2 s2p_400_r2 s2_400_r2; do
  pol=${p%_r*}
  case $pol in none) a="--policy=none";; s2_400) a="--policy=s2 --budget_w=400";; s2p_400) a="--policy=s2p --budget_w=400";; esac
  phase A_$p "$a" A:$GA:ffma B:$GB:gemm
done
D_al=1,8,2,9; P_al=3,10,4,11,5,12,6,13,7,14; D_il=1,2,3,4; P_il=8,9,10,11,12,13,14,5,6,7
for p in gemv32:soloP_al_r0 gemv32:co_il_r0 gemv32:soloD_al_r0 gemv32:co_al_r0 gemv32:soloP_il_r0 gemv32:soloD_il_r0 gemv32:co_al_r1 gemv32:soloD_al_r1 gemv32:soloP_il_r1 gemv32:soloD_il_r1 gemv32:soloP_al_r1 gemv32:co_il_r1 gemv128:soloP_il_r0 gemv128:soloD_al_r0 gemv128:co_il_r0 gemv128:soloP_al_r0 gemv128:soloD_il_r0 gemv128:co_al_r0 gemv128:co_al_r1 gemv128:co_il_r1 gemv128:soloP_il_r1 gemv128:soloP_al_r1 gemv128:soloD_al_r1 gemv128:soloD_il_r1; do
  g=${p%%:*}; c=${p#*:}; base=${c%_r*}
  case $base in
    soloD_al) phase B_${g}_$c "--policy=none" A:$D_al:$g ;;
    soloD_il) phase B_${g}_$c "--policy=none" A:$D_il:$g ;;
    soloP_al) phase B_${g}_$c "--policy=none" B:$P_al:gemm ;;
    soloP_il) phase B_${g}_$c "--policy=none" B:$P_il:gemm ;;
    co_al)    phase B_${g}_$c "--policy=none" A:$D_al:$g B:$P_al:gemm ;;
    co_il)    phase B_${g}_$c "--policy=none" A:$D_il:$g B:$P_il:gemm ;;
  esac
done
echo quit | timeout 20 nvidia-cuda-mps-control
rm -f /dev/shm/vp_A /dev/shm/vp_B
echo "== done $(date -Is)"
