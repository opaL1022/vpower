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
# G3 M2b four-scenario formal (b)(d) v2 (12-06, coordinator; MEASURE "G3 M2b 計分器 SLO"): M2b = scorer SLO (jsrv45 BWA_SLO_REF, pinned ref solo) + evidence cleared at the SLO load; per scenario mixed / pdgo / M2b (bwa_ctrl16) / fixed Y1.
# packs/pack_m2r4_bd.lst: (b) g0 mixed, g1 pdgo, g2 M2b, g3 Y1; (d = WL m, 80% 512 + 20% 8192) g4 mixed, g5 pdgo, g6 M2b, g7 Y1.
# M2b controller SLO from the pinned 974967 mixed solo (g3/ref/). TAG=bHb.
# No set -e / -u (HPC rule).
umask 077
export REF_MS=1.40
VP_DIR="${VP_DIR:-/work/$USER/vp}"
cd "$VP_DIR" || exit 1
exec bash "$VP_DIR/pack5.job.sh" packs/pack_m2r4_bd.lst
