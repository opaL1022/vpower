#!/bin/bash
#SBATCH --partition=dev
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:25:00
# vPower M17: crossover of the placement rule with a tunable bandwidth aggressor: triad on 68 SMs with an idle gap
# between iterations (0/300/800/1600/3200 us) vs decode step (FA3 + MoE E=32, 64 SMs), GPC-spread vs concentrated.
# Solo triad runs give each gap its bandwidth demand. Transparent vGPU, MPS, 2 shuffled rounds.
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
cd "$VP_DIR" || exit 1
OUT="$VP_DIR/m17_$SLURM_JOB_ID"; mkdir -p "$OUT"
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
D_sp=0,1,2,3,4,5,6,7; P_sp=8,9,10,11,12,13,14,15; D_cc=1,8,2,9,3,10,4,11; P_cc=0,15,5,12,6,13,7,14
TEN="$VP_DIR/vp_tenant4"
run() {  # run <name> <decode groups or -> <gap or -> <triad groups>
  local name=$1 dg=$2 gap=$3 tg=$4
  rm -f /dev/shm/vp_A /dev/shm/vp_B
  $CTL --tenants=A,B --secs=14 --period_ms=10 --pci=$PCI --out=$OUT/$name.csv --policy=none > $OUT/$name.ctl 2>&1 &
  [ "$dg" != - ] && env VP_TENANT=A VP_GROUPS=$dg LD_PRELOAD=$SHIM timeout 120 $PY vp_pytenant.py --kind=decstep --experts=32 --secs=5 --tag=A > $OUT/$name.A.out 2>&1 &
  [ "$gap" != - ] && env VP_TENANT=B VP_GROUPS=$tg LD_PRELOAD=$SHIM timeout 120 $TEN --groups=native --kind=triad --gap_us=$gap --secs=12 --tag=B > $OUT/$name.B.out 2>&1 &
  wait
  echo "-- $name"; grep -h -E "TENANT|Error|error" $OUT/$name.*.out | tail -4
}
for p in co800_sp:r0 co0_cc:r0 soloT3200:r0 co1600_cc:r0 co1600_sp:r0 co3200_cc:r0 soloT300:r0 co300_sp:r0 co300_cc:r0 soloT0:r0 soloD_sp:r0 soloD_cc:r0 soloT1600:r0 co800_cc:r0 co3200_sp:r0 soloT800:r0 co0_sp:r0 co0_sp:r1 soloT800:r1 co800_cc:r1 soloT300:r1 soloT0:r1 co0_cc:r1 co3200_cc:r1 co3200_sp:r1 soloT3200:r1 co300_sp:r1 soloD_sp:r1 co800_sp:r1 co300_cc:r1 soloT1600:r1 co1600_sp:r1 soloD_cc:r1 co1600_cc:r1; do
  c=${p%%:*}; r=${p#*:}; name=${c}_$r
  case $c in
    soloD_sp) run $name $D_sp - - ;;
    soloD_cc) run $name $D_cc - - ;;
    soloT*)   run $name - ${c#soloT} $P_sp ;;
    co*_sp)   g=${c#co}; run $name $D_sp ${g%_sp} $P_sp ;;
    co*_cc)   g=${c#co}; run $name $D_cc ${g%_cc} $P_cc ;;
  esac
done
echo quit | timeout 20 nvidia-cuda-mps-control
rm -f /dev/shm/vp_A /dev/shm/vp_B
echo "== done $(date -Is)"
