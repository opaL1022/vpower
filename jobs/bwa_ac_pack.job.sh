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
# DRAFT (12-05, NOT submitted; pd/MEASURE.md "G3 v2 serving 草案"). G3 v2: (a) + (c) in one job, 8 GPUs of one node, via
# opsec-submit: pack5.job.sh on packs/pack_bwa_ac.lst.
#   (a) g0 mixed4096 (v1 solo reference), g1 pd_prio_go, g2 pd_prio_go + BWA v2 (_kcD: pyhook44, reverse rungs Y1/Y2/Y4, ES9 +
#       directional gate, T_v with yield gaps, weights D; SLO 27.1 / 281 ms until its solo is done, then 7.5 x its own solo), g3 pd_prio_go repeat (noise floor);
#       load 1 2.5 5 8 (300 req) + 11..16 (1000 req).
#   (c) g4..g7 the same four arms; SLO 28.2 / 1090 ms until solo, then own solo; load 0.5 1 1.75 (150 req) + 3 3.5 4 4.5 5 (400 req), one grid for all arms.
# Prerequisite: the 2-GPU smoke packs/pack_bwa_c2sm.lst (bwa_c2sm.job.sh) passed; pyhook44 + bwa_ctrl6 + controller / side
# modules staged in $VP_DIR/pyhook44 with md5 checked.
# No set -e / -u (HPC rule).
umask 077
export REF_MS=1.40
VP_DIR="${VP_DIR:-/work/$USER/vp}"
cd "$VP_DIR" || exit 1
exec bash "$VP_DIR/pack5.job.sh" packs/pack_bwa_ac.lst
