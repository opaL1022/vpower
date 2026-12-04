#!/bin/bash
#SBATCH --partition=8gpus
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=40
#SBATCH --mem=320G
#SBATCH --exclude=25a-hgpn004,25a-hgpn006,25a-hgpn007,25a-hgpn008,25a-hgpn009,25a-hgpn010,25a-hgpn036,25a-hgpn[101-177]
#SBATCH --time=00:34:00
#SBATCH --no-requeue
# G3 (a) (pd/MEASURE.md "G3 (a)"; BWA_PLAN 7a S3): wrapper for opsec-submit: pack5.job.sh on packs/pack_bwa_a.lst, 4 GPUs of one node:
# g0 mixed4096 (SCOREBOARD v1 solo reference), g1 pd_prio_go, g2 pd_prio_go + BWA (_kbA: SM axis, k 4, no calib, weights (A),
# busy-time T with tref.json), g3 pd_prio_go repeat (same-job noise floor). Load points as pack_yfa: 1 2.5 5 8 (300 req),
# 11..16 (1000 req), real text, LPCHECK.
# No set -e / -u (HPC rule).
umask 077
export REF_MS=1.40
VP_DIR="${VP_DIR:-/work/$USER/vp}"
cd "$VP_DIR" || exit 1
exec bash "$VP_DIR/pack5.job.sh" packs/pack_bwa_a.lst
