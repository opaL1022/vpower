#!/bin/bash
#SBATCH --partition=8gpus
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=20
#SBATCH --mem=160G
#SBATCH --exclude=25a-hgpn004,25a-hgpn006,25a-hgpn007,25a-hgpn008,25a-hgpn009,25a-hgpn010,25a-hgpn036,25a-hgpn[101-177]
#SBATCH --time=00:36:00
#SBATCH --no-requeue
# G3 X3L diagnostic (12-05; pd/MEASURE.md "G3 X3 確認"): X3 with every probe decision logged (bwa_ctrl10.X3L, pyhook45 field xd),
# behaviour identical to X3. g0 (a) and g1 (c), same loads as 972794 / 973004. Question: why X3 makes no accept at (a) r1-r13.
# No set -e / -u (HPC rule).
umask 077
export REF_MS=1.40
VP_DIR="${VP_DIR:-/work/$USER/vp}"
cd "$VP_DIR" || exit 1
exec bash "$VP_DIR/pack5.job.sh" packs/pack_x3l.lst
