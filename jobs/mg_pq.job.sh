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
# PRIO deadlock H1/H2 microbench (pd/MULTIGPU_P2_DESIGN.md section 27). One GPU, no SGLang. Every arm is its own
# python process (CUDA_DEVICE_MAX_CONNECTIONS is read at cuInit), wrapped in timeout; one JSON line per sub-run.
# No set -e / -u (HPC rule).
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
D=$VP_DIR/pq
OUT="${OUT:-$VP_DIR/mgpq_${SLURM_JOB_ID:-x}}"
mkdir -p "$OUT" && chmod 700 "$OUT"
R=$(ls -d $HOME/q?ub/root); PY=$R/venv/sglang/bin/python3
export TMPDIR="$OUT/tmp"; mkdir -p "$TMPDIR"
echo "== mg_pq $(hostname) $(date -Is) CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
md5sum $D/vp_pq.cu $D/pq_bench.py $D/vp_pq.so | sed "s#$HOME#~#g; s/^/   /"
nvidia-smi --query-gpu=name,clocks.sm,clocks_throttle_reasons.active,power.draw,temperature.gpu --format=csv | tee $OUT/health.csv
unset CUDA_DEVICE_MAX_CONNECTIONS
run() {
  local conn=$1; shift
  CUDA_DEVICE_MAX_CONNECTIONS=$conn timeout 200 $PY $D/pq_bench.py --lib $D/vp_pq.so "$@" >> $OUT/pq.jsonl 2>> $OUT/pq.err
  echo "rc=$? conn=$conn $* $(date +%T)" | tee -a $OUT/pq.rc
}
S1=$(seq -s, -f "raw:%g:1" 0 16); S0=$(seq -s, -f "raw:%g:0" 0 16)
for r in 1 2 3; do run 1 --layouts raw:0:1 --tag c1_pos --rep $r; done
run 1 --layouts torch:0 --tag c1_torch
run 1 --layouts raw:0:1 --plaunch direct --tag c1_direct
run 8 --layouts $S1 --tag c8_sweep_prio
run 8 --layouts $S0 --tag c8_sweep_noprio
for k in 0 1 2 3 4 5 6 7; do run 8 --layouts torch:$k --tag c8_torch; done
run 32 --layouts raw:0:1,raw:7:1,raw:15:1,raw:31:1 --tag c32_raw
for k in 0 1 2 3; do run 32 --layouts torch:$k --tag c32_torch; done
for r in 1 2 3; do run 1 --layouts gctx:1 --tag c1_gctx --rep $r; done
run 8 --layouts gctx:1 --tag c8_gctx
run 8 --mode prio --layouts torch:0 --tag q_c8_torch
run 8 --mode prio --layouts raw:1:0 --tag q_c8_noprio
run 8 --mode prio --layouts raw:1:1 --tag q_c8_rawprio
run 1 --mode prio --layouts gctx:1 --tag q_c1_gctx
run 8 --mode prio --layouts gctx:1 --tag q_c8_gctx
run 32 --mode prio --layouts torch:0 --tag q_c32_torch
nvidia-smi --query-gpu=name,clocks.sm,clocks_throttle_reasons.active,power.draw,temperature.gpu --format=csv | tee -a $OUT/health.csv
echo "== mg_pq done $(date -Is)"
