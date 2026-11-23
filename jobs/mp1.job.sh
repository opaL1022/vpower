#!/bin/bash
#SBATCH --partition=dev
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --time=00:15:00
# vPower MP1: do the GPC channels also exist under MPS SM-percentage limits (CUDA_MPS_ACTIVE_THREAD_PERCENTAGE),
# the other common way to split SMs? Same job, same node: Green Context reference arms vs MPS-percentage arms.
#  (1) tensor -> same-GPC clock: FFMA victim (~32 SMs) + HMMA aggressor (~48 SMs)
#  (2) per-GPC bandwidth: GEMV / MoE solo at ~64 SMs
#  (3) co-run: MoE decode-like (~64 SMs) + GEMM prefill-like (rest)
# Also: is MIG available / enabled on this node (read-only query)?
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
cd "$VP_DIR" || exit 1
OUT="$VP_DIR/mp1_$SLURM_JOB_ID"; mkdir -p "$OUT"
T="$VP_DIR/vp_tenant5"
echo "== node $(hostname) $(date -Is)"
echo "== MIG query"
nvidia-smi --query-gpu=name,mig.mode.current,mig.mode.pending --format=csv 2>&1 | head -3
nvidia-smi mig -lgip 2>&1 | head -5
export CUDA_MPS_PIPE_DIRECTORY="$VP_DIR/mps_pipe.$SLURM_JOB_ID"
export CUDA_MPS_LOG_DIRECTORY="$VP_DIR/mps_log.$SLURM_JOB_ID"
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
timeout 20 nvidia-cuda-mps-control -d || echo "MPS start failed"
sleep 2
SECS=6
# run <name> <tag>:<pct or ->:<groups>:<kind> ...   pct '-' = no MPS limit; groups 'native' = plain stream
run() {
  local name=$1; shift
  for spec in "$@"; do
    IFS=: read t p g k <<< "$spec"
    if [ "$p" = "-" ]; then
      timeout 60 "$T" --groups=$g --kind=$k --secs=$SECS --tag=$t > $OUT/$name.$t.out 2>&1 &
    else
      CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=$p timeout 60 "$T" --groups=$g --kind=$k --secs=$SECS --tag=$t > $OUT/$name.$t.out 2>&1 &
    fi
  done
  wait
  echo "-- $name"; grep -h -E "^TENANT|\[tenant\]|rror" $OUT/$name.*.out | cut -c1-300
}
for r in 1 2; do
  echo "#### round $r"
  # (1) clock channel
  run g_solo      A:-:1,8,2,9:ffma
  run g_inter     A:-:1,2,3,4:ffma          B:-:8,9,10,11,12,13:hmma
  run g_align     A:-:1,8,2,9:ffma          B:-:3,10,4,11,5,12:hmma
  run p_solo      A:25:native:ffma
  run p_hmma      A:25:native:ffma          B:36:native:hmma
  # (2) bandwidth, solo
  run g_spr_gemv  A:-:0,1,2,3,4,5,6,7:gemv32
  run g_con_gemv  A:-:1,8,2,9,3,10,4,11:gemv32
  run p_gemv      A:48:native:gemv32
  run g_spr_moe   A:-:0,1,2,3,4,5,6,7:moe
  run g_con_moe   A:-:1,8,2,9,3,10,4,11:moe
  run p_moe       A:48:native:moe
  run full_moe    A:-:native:moe
  # (3) co-run decode-like MoE + prefill-like GEMM
  run g_spr_co    A:-:0,1,2,3,4,5,6,7:moe   B:-:8,9,10,11,12,13,14:gemm
  run g_con_co    A:-:1,8,2,9,3,10,4,11:moe B:-:0,5,12,6,13,7,14:gemm
  run p_co        A:48:native:moe           B:52:native:gemm
done
echo quit | timeout 20 nvidia-cuda-mps-control
echo "== done $(date -Is)"
