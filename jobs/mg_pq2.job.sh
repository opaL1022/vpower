#!/bin/bash
#SBATCH --partition=8gpus
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --exclude=25a-hgpn004,25a-hgpn006,25a-hgpn007,25a-hgpn008,25a-hgpn009,25a-hgpn010,25a-hgpn016,25a-hgpn036,25a-hgpn[101-177]
#SBATCH --time=00:30:00
#SBATCH --no-requeue
# PRIO deadlock microbench v2 (pd/MULTIGPU_P2_DESIGN.md section 31): D graph = spinner + 64 dependent tiny kernels behind it (H1'). One GPU, no SGLang. Every arm is its own
# python process (CUDA_DEVICE_MAX_CONNECTIONS is read at cuInit), wrapped in timeout; one JSON line per sub-run.
# No set -e / -u (HPC rule).
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
D=$VP_DIR/pq
OUT="${OUT:-$VP_DIR/mgpq2_${SLURM_JOB_ID:-x}}"
mkdir -p "$OUT" && chmod 700 "$OUT"
R=$(ls -d $HOME/q?ub/root); PY=$R/venv/sglang/bin/python3
export TMPDIR="$OUT/tmp"; mkdir -p "$TMPDIR"
echo "== mg_pq2 $(hostname) $(date -Is) CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
md5sum $D/vp_pq.cu $D/pq_bench.py $D/vp_pq.so | sed "s#$HOME#~#g; s/^/   /"
nvidia-smi --query-gpu=name,clocks.sm,clocks_throttle_reasons.active,power.draw,temperature.gpu --format=csv | tee $OUT/health.csv
unset CUDA_DEVICE_MAX_CONNECTIONS
run() {
  local conn=$1; shift
  CUDA_DEVICE_MAX_CONNECTIONS=$conn timeout 200 $PY $D/pq_bench.py --lib $D/vp_pq.so "$@" >> $OUT/pq.jsonl 2>> $OUT/pq.err
  echo "rc=$? conn=$conn $* $(date +%T)" | tee -a $OUT/pq.rc
}
S1=$(seq -s, -f "raw:%g:1" 0 16)
X="--dsucc 64"
for r in 1 2 3; do run 1 --layouts raw:0:1 $X --tag c1_pos2 --rep $r; done
run 1 --layouts torch:0 $X --tag c1_torch2
run 8 --layouts raw:0:1 --tag c8_nosucc_ctrl
run 8 --layouts $S1 $X --tag c8_sweep2
for k in 0 1 2 3 4 5 6 7; do run 8 --layouts torch:$k $X --tag c8_torch2; done
for k in 0 1 2 3; do run 32 --layouts torch:$k $X --tag c32_torch2; done
for r in 1 2 3; do run 1 --layouts gctx:1 $X --tag c1_gctx2 --rep $r; done
for r in 1 2 3; do run 8 --layouts gctx:1 $X --tag c8_gctx2 --rep $r; done
nvidia-smi --query-gpu=name,clocks.sm,clocks_throttle_reasons.active,power.draw,temperature.gpu --format=csv | tee -a $OUT/health.csv
echo "== mg_pq2 done $(date -Is)"
