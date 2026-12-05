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
# G3 M2b formal (12-05; pd/MEASURE.md "G3 M2"): same spec as bwa_x3ac2_pack.job.sh (973004) with _kcM2b (bwa_ctrl16.M2b) as the
# controller arm. packs/pack_m2b_ac.lst: (a) g0 pdgo, g1 pdgo, g2 M2b, g3 fixed Y1; (c) g4 pdgo, g5 pdgo, g6 M2b, g7 fixed Y1.
# TAG=b8a. Submitted twice (replicate, coordinator 12-05). v1 ref pinned to 972794's mixed solo.
# No set -e / -u (HPC rule).
umask 077
export REF_MS=1.40
VP_DIR="${VP_DIR:-/work/$USER/vp}"
cd "$VP_DIR" || exit 1
exec bash "$VP_DIR/pack5.job.sh" packs/pack_m2b_ac.lst
