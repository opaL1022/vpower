#!/bin/bash
#SBATCH --partition=dev
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:25:00
# vPower M15: two bandwidth-bound tenants (MoE or GEMV), 48 SMs each: separate whole GPCs (3 each) vs sharing GPCs
# (half of 6 GPCs each). Quantifies the per-GPC bandwidth port as a shared resource. Solo references for A.
# Transparent vGPU, MPS, 2 shuffled rounds.
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
cd "$VP_DIR" || exit 1
OUT="$VP_DIR/m15_$SLURM_JOB_ID"; mkdir -p "$OUT"
SHIM="$VP_DIR/vp_shim3.so"; CTL="$VP_DIR/vp_ctl3"
R=$(ls -d $HOME/q?ub/root); PY=$R/venv/sglang/bin/python3
export VP_PROBE_PTX="$VP_DIR/vp_probes.ptx" VP_PROBE_MS=100
PCI=$(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader | head -1)
echo "== node $(hostname) $(date -Is)"
export CUDA_MPS_PIPE_DIRECTORY="$VP_DIR/mps_pipe.$SLURM_JOB_ID"
export CUDA_MPS_LOG_DIRECTORY="$VP_DIR/mps_log.$SLURM_JOB_ID"
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
timeout 20 nvidia-cuda-mps-control -d || echo "MPS start failed"
sleep 2
TEN="$VP_DIR/vp_tenant3"
A_sep=1,8,2,9,3,10; B_sep=4,11,5,12,6,13; A_sh=1,2,3,4,5,6; B_sh=8,9,10,11,12,13
run() {  # run <name> <kind> <A groups> [B groups]
  local name=$1 k=$2 ga=$3 gb=$4
  rm -f /dev/shm/vp_A /dev/shm/vp_B
  $CTL --tenants=A,B --secs=9 --period_ms=10 --pci=$PCI --out=$OUT/$name.csv --policy=none > $OUT/$name.ctl 2>&1 &
  env VP_TENANT=A VP_GROUPS=$ga LD_PRELOAD=$SHIM timeout 60 $TEN --groups=native --kind=$k --secs=4 --tag=A > $OUT/$name.A.out 2>&1 &
  [ -n "$gb" ] && env VP_TENANT=B VP_GROUPS=$gb LD_PRELOAD=$SHIM timeout 60 $TEN --groups=native --kind=$k --secs=4 --tag=B > $OUT/$name.B.out 2>&1 &
  wait
  echo "-- $name"; grep -h -E "TENANT|Error|error" $OUT/$name.*.out | tail -4
}
for p in gemv32:soloA_sh:r0 gemv32:soloA_sep:r0 moe:co_sh:r0 moe:soloA_sep:r0 gemv32:co_sep:r0 moe:co_sep:r0 moe:soloA_sh:r0 gemv32:co_sh:r0 gemv32:co_sep:r1 moe:co_sh:r1 gemv32:co_sh:r1 moe:co_sep:r1 moe:soloA_sh:r1 gemv32:soloA_sh:r1 gemv32:soloA_sep:r1 moe:soloA_sep:r1; do
  IFS=: read k c r <<< "$p"; name=${k}_${c}_$r
  case $c in
    soloA_sep) run $name $k $A_sep ;;
    soloA_sh)  run $name $k $A_sh ;;
    co_sep)    run $name $k $A_sep $B_sep ;;
    co_sh)     run $name $k $A_sh $B_sh ;;
  esac
done
echo quit | timeout 20 nvidia-cuda-mps-control
rm -f /dev/shm/vp_A /dev/shm/vp_B
echo "== done $(date -Is)"
