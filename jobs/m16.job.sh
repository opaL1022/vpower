#!/bin/bash
#SBATCH --partition=dev
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:25:00
# vPower M16: crossover of the placement rule. Decode step (FA3 + MoE E=32, 64 SMs) co-located with a prefill GEMM of
# tunable memory intensity (8192 x K x 8192, K = 8192/2048/512/128) on 68 SMs; decode GPC-spread vs concentrated.
# Solo prefill (spread groups) gives each K its bandwidth demand. Transparent vGPU, MPS, 2 shuffled rounds.
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
cd "$VP_DIR" || exit 1
OUT="$VP_DIR/m16_$SLURM_JOB_ID"; mkdir -p "$OUT"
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
run() {  # run <name> <decode groups or -> <prefill K or -> <prefill groups>
  local name=$1 dg=$2 k=$3 pg=$4
  rm -f /dev/shm/vp_A /dev/shm/vp_B
  $CTL --tenants=A,B --secs=14 --period_ms=10 --pci=$PCI --out=$OUT/$name.csv --policy=none > $OUT/$name.ctl 2>&1 &
  [ "$dg" != - ] && env VP_TENANT=A VP_GROUPS=$dg LD_PRELOAD=$SHIM timeout 120 $PY vp_pytenant.py --kind=decstep --experts=32 --secs=5 --tag=A > $OUT/$name.A.out 2>&1 &
  [ "$k" != - ] && env VP_TENANT=B VP_GROUPS=$pg LD_PRELOAD=$SHIM timeout 120 $PY vp_pytenant.py --kind=prefill --k=$k --secs=7 --tag=B > $OUT/$name.B.out 2>&1 &
  wait
  echo "-- $name"; grep -h -E "TENANT|eff_TBps|Error|error" $OUT/$name.*.out | tail -5
}
for p in co2048_cc:r0 co2048_sp:r0 soloP128:r0 co128_sp:r0 co8192_cc:r0 co8192_sp:r0 co512_cc:r0 soloD_sp:r0 co128_cc:r0 soloD_cc:r0 soloP8192:r0 soloP512:r0 soloP2048:r0 co512_sp:r0 co8192_cc:r1 co512_sp:r1 soloD_sp:r1 soloP128:r1 soloP8192:r1 soloP2048:r1 co8192_sp:r1 co512_cc:r1 co2048_sp:r1 co128_sp:r1 soloP512:r1 soloD_cc:r1 co128_cc:r1 co2048_cc:r1; do
  c=${p%%:*}; r=${p#*:}; name=${c}_$r
  case $c in
    soloD_sp) run $name $D_sp - - ;;
    soloD_cc) run $name $D_cc - - ;;
    soloP*)   run $name - ${c#soloP} $P_sp ;;
    co*_sp)   k=${c#co}; run $name $D_sp ${k%_sp} $P_sp ;;
    co*_cc)   k=${c#co}; run $name $D_cc ${k%_cc} $P_cc ;;
  esac
done
echo quit | timeout 20 nvidia-cuda-mps-control
rm -f /dev/shm/vp_A /dev/shm/vp_B
echo "== done $(date -Is)"
