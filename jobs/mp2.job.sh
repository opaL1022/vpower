#!/bin/bash
#SBATCH --partition=dev
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --exclude=25a-hgpn010
#SBATCH --time=00:20:00
# vPower MP2: isolation mechanisms for two independent processes under MPS, per interference channel.
# Victim A (latency kernels): ffma (clock-bound), gemv32 (bandwidth-bound), moe (bandwidth, MoE).
# Aggressor B: hmma (tensor / same-GPC clock), gemm (power + compute), triad (bandwidth).
# Mechanisms: none (both unrestricted), pct (MPS active-thread % 50/50), prio (B MPS client priority 1),
#             green (A = half of every GPC, B = other halves: explicit Green Context groups), solo references.
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
cd "$VP_DIR" || exit 1
OUT="$VP_DIR/mp2_$SLURM_JOB_ID"; mkdir -p "$OUT"
T="$VP_DIR/vp_tenant5"
export CUDA_MPS_PIPE_DIRECTORY="$VP_DIR/mps_pipe.$SLURM_JOB_ID" CUDA_MPS_LOG_DIRECTORY="$VP_DIR/mps_log.$SLURM_JOB_ID"
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
echo "== node $(hostname) $(date -Is)"
timeout 20 nvidia-cuda-mps-control -d || echo "MPS start failed"
sleep 2
SECS=6
run() {  # run <name> <A env>|<A groups>|<A kind> <B env>|<B groups>|<B kind>   (B part optional)
  local name=$1; shift
  for spec in "$@"; do
    IFS='|' read t e g k <<< "$spec"
    env $e timeout 60 "$T" --groups=$g --kind=$k --secs=$SECS --tag=$t > $OUT/$name.$t.out 2>&1 &
  done
  wait
  echo "-- $name"; grep -h "^TENANT" $OUT/$name.*.out
}
for r in 1 2; do
  echo "#### round $r"
  for a in ffma gemv32 moe; do
    run solo_$a     "A||native|$a"
    run solo50_$a   "A|CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=50|native|$a"
    run greenA_$a   "A||0,1,2,3,4,5,6,7|$a"
    for b in hmma gemm triad; do
      run none_${a}_$b  "A||native|$a"   "B||native|$b"
      run pct_${a}_$b   "A|CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=50|native|$a" "B|CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=50|native|$b"
      run prio_${a}_$b  "A||native|$a"   "B|CUDA_MPS_CLIENT_PRIORITY=1|native|$b"
      run green_${a}_$b "A||0,1,2,3,4,5,6,7|$a" "B||8,9,10,11,12,13,14|$b"
    done
  done
done
echo quit | timeout 20 nvidia-cuda-mps-control
echo "== done $(date -Is)"
