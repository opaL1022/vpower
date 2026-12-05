#!/bin/bash
#SBATCH --partition=8gpus
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=80
#SBATCH --mem=640G
#SBATCH --exclude=25a-hgpn004,25a-hgpn006,25a-hgpn007,25a-hgpn008,25a-hgpn009,25a-hgpn010,25a-hgpn016,25a-hgpn036,25a-hgpn[101-177]
#SBATCH --time=00:36:00
#SBATCH --no-requeue
# G3 M3 formal (a)(c) (DRAFT 12-05 night, not submitted; pd/MEASURE.md "G3 M3"): per scenario mixed / pdgo / M3 / fixed Y1,
# packs/pack_m3_ac.lst: (a) g0 mixed, g1 pdgo, g2 M3, g3 fixed Y1; (c) g4 mixed, g5 pdgo, g6 M3, g7 fixed Y1.
# TAG=bAc. v1 ref pinned to 972794 mixed solo.
# No set -e / -u (HPC rule).
umask 077
export REF_MS=1.40
VP_DIR="${VP_DIR:-/work/$USER/vp}"
cd "$VP_DIR" || exit 1
exec bash "$VP_DIR/pack5.job.sh" packs/pack_m3_ac.lst
