#!/bin/bash
#SBATCH --partition=8gpus
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=80
#SBATCH --mem=640G
#SBATCH --exclude=25a-hgpn004,25a-hgpn006,25a-hgpn007,25a-hgpn008,25a-hgpn009,25a-hgpn010,25a-hgpn036,25a-hgpn[101-177]
#SBATCH --time=00:36:00
#SBATCH --no-requeue
# G3 X3 confirmation (12-05; pd/MEASURE.md "G3 X3 正式"): same spec as bwa_x3ac_pack.job.sh (972794) but the mixed arm is
# replaced by a second pd_prio_go arm in each scenario (coordinator 12-05: mixed reference already measured twice). Reason: in
# 972794 the (c) pdgo arm scored 3.30 vs 3.56 in 972546 while Y1/mixed reproduced, so X3's (c) +7% over same-job pdgo is
# unproven; two pdgo arms per scenario give a same-job pdgo spread. v1 ref is pinned to 972794's mixed solo (no solo arm here).
# packs/pack_x3_ac2.lst: (a) g0 pdgo, g1 pdgo, g2 X3, g3 Y1; (c) g4 pdgo, g5 pdgo, g6 X3, g7 Y1. TAG=b3b.
# No set -e / -u (HPC rule).
umask 077
export REF_MS=1.40
VP_DIR="${VP_DIR:-/work/$USER/vp}"
cd "$VP_DIR" || exit 1
exec bash "$VP_DIR/pack5.job.sh" packs/pack_x3_ac2.lst
