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
# G3 M2b final clean table (12-05 night; pd/MEASURE.md "G3 M2c"): one job, per scenario mixed / pdgo / M2b / fixed Y1,
# packs/pack_m2b_fin.lst: (a) g0 mixed, g1 pdgo, g2 M2b, g3 fixed Y1; (c) g4 mixed, g5 pdgo, g6 M2b, g7 fixed Y1. M2b uses pyhook45 with
# the logging-only yield / decode-launch timestamps in the steplog. TAG=b9f. v1 ref pinned to 972794 mixed solo.
# No set -e / -u (HPC rule).
umask 077
export REF_MS=1.40
VP_DIR="${VP_DIR:-/work/$USER/vp}"
cd "$VP_DIR" || exit 1
exec bash "$VP_DIR/pack5.job.sh" packs/pack_m2b_fin.lst
