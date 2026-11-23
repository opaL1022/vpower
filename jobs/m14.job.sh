#!/bin/bash
#SBATCH --partition=dev
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:25:00
# vPower M14: why does GPC-spread decode lose its advantage when co-located? Decode step (FA3 + MoE E=32) vs an aggressor
# on the other 68 SMs that uses one channel only: hmma (tensor clock, no memory), triad (memory, no tensor), or the real
# prefill matmul; GPC-spread vs concentrated, 2 shuffled rounds.
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
cd "$VP_DIR" || exit 1
OUT="$VP_DIR/m14_$SLURM_JOB_ID"; mkdir -p "$OUT"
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
TEN="$VP_DIR/vp_tenant3"
run2() {  # run2 <name> <decode groups> <aggressor kind or -> <aggressor groups>
  local name=$1 dg=$2 ak=$3 ag=$4
  rm -f /dev/shm/vp_A /dev/shm/vp_B
  $CTL --tenants=A,B --secs=14 --period_ms=10 --pci=$PCI --out=$OUT/$name.csv --policy=none > $OUT/$name.ctl 2>&1 &
  env VP_TENANT=A VP_GROUPS=$dg LD_PRELOAD=$SHIM timeout 120 $PY vp_pytenant.py --kind=decstep --experts=32 --secs=5 --tag=A > $OUT/$name.A.out 2>&1 &
  case $ak in
    -) ;;
    prefill) env VP_TENANT=B VP_GROUPS=$ag LD_PRELOAD=$SHIM timeout 120 $PY vp_pytenant.py --kind=prefill --secs=7 --tag=B > $OUT/$name.B.out 2>&1 & ;;
    *) env VP_TENANT=B VP_GROUPS=$ag LD_PRELOAD=$SHIM timeout 120 $TEN --groups=native --kind=$ak --secs=12 --tag=B > $OUT/$name.B.out 2>&1 & ;;
  esac
  wait
  echo "-- $name"; grep -h -E "TENANT|Error|error" $OUT/$name.*.out | tail -4
}
for p in coprefill_sp:r0 coprefill_cc:r0 soloD_cc:r0 cohmma_sp:r0 cotriad_sp:r0 cotriad_cc:r0 cohmma_cc:r0 soloD_sp:r0 soloD_sp:r1 coprefill_sp:r1 cohmma_cc:r1 cohmma_sp:r1 soloD_cc:r1 cotriad_cc:r1 cotriad_sp:r1 coprefill_cc:r1; do
  c=${p%%:*}; r=${p#*:}; name=${c}_$r
  case $c in
    soloD_sp) run2 $name $D_sp - - ;;
    soloD_cc) run2 $name $D_cc - - ;;
    co*_sp) run2 $name $D_sp $(echo $c | sed 's/^co//; s/_sp$//') $P_sp ;;
    co*_cc) run2 $name $D_cc $(echo $c | sed 's/^co//; s/_cc$//') $P_cc ;;
  esac
done
echo quit | timeout 20 nvidia-cuda-mps-control
rm -f /dev/shm/vp_A /dev/shm/vp_B
echo "== done $(date -Is)"
