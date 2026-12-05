#!/bin/bash
#SBATCH --partition=8gpus
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=20
#SBATCH --mem=160G
#SBATCH --exclude=25a-hgpn004,25a-hgpn006,25a-hgpn007,25a-hgpn008,25a-hgpn009,25a-hgpn010,25a-hgpn036,25a-hgpn[101-177]
#SBATCH --time=00:18:00
#SBATCH --no-requeue
# DRAFT (12-05, NOT submitted; pd/MEASURE.md "G3 v2 serving 草案"). 2-GPU smoke of pyhook44 before bwa_ac_pack: warm, solo,
# (a) 13 req/s x 600; g0 pd_prio_go + _kcD (controller free), g1 the same pinned at Y1 (BWA_FIXED=Y1: T_v / T_l at Y1 from the
# controller's own log, against g0's origin windows). Pass (else stop and report): no Traceback; "weight"/"yield s" summary lines present;
# bad clock 0; yield seconds > 0 whenever a Y rung was set; solo outputs equal to pd_prio_go's; LPCHECK unchanged.
# No set -e / -u (HPC rule).
umask 077
export REF_MS=1.40
VP_DIR="${VP_DIR:-/work/$USER/vp}"
cd "$VP_DIR" || exit 1
exec bash "$VP_DIR/pack5.job.sh" packs/pack_bwa_c2sm.lst
