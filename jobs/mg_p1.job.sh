#!/bin/bash
#SBATCH --partition=8gpus
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --exclude=25a-hgpn004,25a-hgpn006,25a-hgpn007,25a-hgpn008,25a-hgpn009,25a-hgpn010,25a-hgpn016,25a-hgpn036,25a-hgpn[101-177]
#SBATCH --time=00:20:00
#SBATCH --no-requeue
# Multi-GPU P1 microbench (12-06, pd/MULTIGPU_PLAN.md): topology, then all-reduce on green-context partitions (g3/mb_ar_greenctx.py).
# No set -e / -u (HPC rule).
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
cd "$VP_DIR" || exit 1
OUT="$VP_DIR/mgp1_${SLURM_JOB_ID}"; mkdir -p "$OUT" "$OUT/tmp"; chmod 700 "$OUT"
export TMPDIR="$OUT/tmp"
R=$(ls -d $HOME/q?ub/root); PY=$R/venv/sglang/bin/python3
echo "== node $(hostname) $(date -Is)"
nvidia-smi --query-gpu=index,name,pci.bus_id,reasons.active --format=csv
nvidia-smi topo -m
nvidia-smi nvlink -s | head -40
nvidia-smi -q | grep -iE "fabric|clique|nvswitch" | head -12
echo "== microbench $(date +%T)"
MB_HANG_S=90 timeout 900 $PY -m torch.distributed.run --nproc_per_node 2 --master_port $((20000 + SLURM_JOB_ID % 20000)) \
  $VP_DIR/g3/mb_ar_greenctx.py $OUT/mb.jsonl > $OUT/mb.log 2>&1
echo "   rc=$? $(date +%T)"
tail -5 $OUT/mb.log
grep -c '"part"' $OUT/mb.jsonl
echo "== done $(date -Is)"
