#!/bin/bash
#SBATCH --partition=8gpus
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=40
#SBATCH --mem=320G
#SBATCH --exclude=25a-hgpn004,25a-hgpn006,25a-hgpn007,25a-hgpn008,25a-hgpn009,25a-hgpn010,25a-hgpn016,25a-hgpn036,25a-hgpn[101-177]
#SBATCH --time=00:36:00
#SBATCH --no-requeue
# G3 M2b with the scorer's SLO (12-06, coordinator; pd/MEASURE.md "975301" -> "M2b 計分器 SLO"): controller SLO = 7.5 x the
# reference mixed solo TTFT per input length (jsrv45 + g3/slo_ref.py) and the evidence cleared at the SLO load (pyhook45).
# packs/pack_m2b_ref.lst: g0 (a), g1 (b), g2 (c), g3 (d); one M2b arm each. TAG=bGr.
# No set -e / -u (HPC rule).
umask 077
export REF_MS=1.40
VP_DIR="${VP_DIR:-/work/$USER/vp}"
cd "$VP_DIR" || exit 1
exec bash "$VP_DIR/pack5.job.sh" packs/pack_m2b_ref.lst
