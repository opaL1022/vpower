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
# G3 M3 formal (b)(d) (DRAFT 12-05 night, not submitted; pd/MEASURE.md "G3 M3"): per scenario mixed / pdgo / M3 / fixed Y1,
# packs/pack_m3_bd.lst: (b) g0 mixed, g1 pdgo, g2 M3, g3 Y1; (d = WL m, 80% 512 + 20% 8192) g4 mixed, g5 pdgo, g6 M3, g7 Y1.
# Controller SLOs come from each arm's own solo (VP_BWA_SLO_FILE); the pack's BWA_SLO_* are only the pre-solo default. TAG=bBd.
# No set -e / -u (HPC rule).
umask 077
export REF_MS=1.40
VP_DIR="${VP_DIR:-/work/$USER/vp}"
cd "$VP_DIR" || exit 1
exec bash "$VP_DIR/pack5.job.sh" packs/pack_m3_bd.lst
