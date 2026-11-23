#!/bin/bash
#SBATCH --partition=dev
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:25:00
# vPower M13: same-GPU PD with a realistic decode step (FA3 decode attention + MoE bmm, experts 0/8/32) on 64 SMs and a
# prefill matmul tenant on 68 SMs, GPC-spread (decode = half of every GPC) vs concentrated (decode = 4 whole GPCs),
# solo and co-located under MPS, transparent vGPU (Python tenants, VP_GROUPS), 2 shuffled rounds.
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
cd "$VP_DIR" || exit 1
OUT="$VP_DIR/m13_$SLURM_JOB_ID"; mkdir -p "$OUT"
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
run() {  # run <name> <tenant:groups:kind:experts> ...
  local name=$1; shift
  rm -f /dev/shm/vp_A /dev/shm/vp_B
  $CTL --tenants=A,B --secs=14 --period_ms=10 --pci=$PCI --out=$OUT/$name.csv --policy=none > $OUT/$name.ctl 2>&1 &
  for spec in "$@"; do
    IFS=: read t g k e <<< "$spec"
    env VP_TENANT=$t VP_GROUPS=$g LD_PRELOAD=$SHIM timeout 120 $PY vp_pytenant.py --kind=$k --experts=$e --secs=5 --tag=$t > $OUT/$name.$t.out 2>&1 &
  done
  wait
  echo "-- $name"; grep -h -E "TENANT|Error|error" $OUT/$name.*.out | tail -4
}
for p in soloP_sp:0:r0 co_sp:0:r0 soloP_cc:0:r0 soloD_sp:0:r0 soloD_cc:32:r0 co_sp:8:r0 soloD_cc:8:r0 soloD_sp:32:r0 soloD_cc:0:r0 co_cc:8:r0 soloD_sp:8:r0 co_cc:32:r0 co_cc:0:r0 co_sp:32:r0 soloD_sp:8:r1 soloD_sp:32:r1 soloD_cc:32:r1 co_cc:8:r1 soloD_cc:8:r1 co_cc:0:r1 co_sp:32:r1 soloD_sp:0:r1 co_sp:8:r1 co_cc:32:r1 soloD_cc:0:r1 soloP_cc:0:r1 soloP_sp:0:r1 co_sp:0:r1; do
  IFS=: read c e r <<< "$p"; name=${c}_E${e}_$r
  case $c in
    soloD_sp) run $name A:$D_sp:decstep:$e ;;
    soloD_cc) run $name A:$D_cc:decstep:$e ;;
    soloP_sp) run $name B:$P_sp:prefill:0 ;;
    soloP_cc) run $name B:$P_cc:prefill:0 ;;
    co_sp)    run $name A:$D_sp:decstep:$e B:$P_sp:prefill:0 ;;
    co_cc)    run $name A:$D_cc:decstep:$e B:$P_cc:prefill:0 ;;
  esac
done
echo quit | timeout 20 nvidia-cuda-mps-control
rm -f /dev/shm/vp_A /dev/shm/vp_B
echo "== done $(date -Is)"
