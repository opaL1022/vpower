#!/bin/bash
#SBATCH --partition=8gpus
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --exclude=25a-hgpn004,25a-hgpn006,25a-hgpn007,25a-hgpn008,25a-hgpn009,25a-hgpn010,25a-hgpn016,25a-hgpn036,25a-hgpn[101-177]
#SBATCH --time=00:25:00
#SBATCH --no-requeue
# Multi-GPU P1b microbench (12-06): contention mechanism for the D all-reduce under P traffic (g3/mb_ar_contend.py).
# No set -e / -u (HPC rule).
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
cd "$VP_DIR" || exit 1
OUT="$VP_DIR/mgp1b_${SLURM_JOB_ID}"; mkdir -p "$OUT" "$OUT/tmp"; chmod 700 "$OUT"
export TMPDIR="$OUT/tmp"
R=$(ls -d $HOME/q?ub/root); PY=$R/venv/sglang/bin/python3
echo "== node $(hostname) $(date -Is)"
echo "== microbench $(date +%T)"
for NCH in default 4 16; do
  if [ "$NCH" = default ]; then unset NCCL_MIN_NCHANNELS NCCL_MAX_NCHANNELS; else export NCCL_MIN_NCHANNELS=$NCH NCCL_MAX_NCHANNELS=$NCH; fi
  echo "== nch=$NCH $(date +%T)"
  MB_HANG_S=90 timeout 600 $PY -m torch.distributed.run --nproc_per_node 2 --master_port $((20000 + (SLURM_JOB_ID + ${#NCH}) % 20000)) \
    $VP_DIR/g3/mb_ar_contend.py $OUT/mb.jsonl >> $OUT/mb.log 2>&1
  echo "   rc=$? $(date +%T)"
done
tail -5 $OUT/mb.log
grep -c '"part"' $OUT/mb.jsonl
echo "== done $(date -Is)"
