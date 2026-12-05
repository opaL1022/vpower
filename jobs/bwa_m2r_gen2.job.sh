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
# G3 generalization test 2 (12-06, coordinator; MEASURE "G3 泛化測試 2"): M2b v2 unchanged, same-trace fixed references.
# packs/pack_m2r_gen2.lst: g0 (a) M2b, g1 (a) Y1 -- rates 13 13.0 16 13.00 13.000 11; g2 (c) M2b, g3 (c) pdgo -- 3.5 4.5 3.50 3.
# 1000 requests per segment, each segment its own disjoint 1000-prompt slice (TEXTPOOL); repeated rate = distinct name. TAG=bKg.
# No set -e / -u (HPC rule).
umask 077
export REF_MS=1.40
VP_DIR="${VP_DIR:-/work/$USER/vp}"
cd "$VP_DIR" || exit 1
exec bash "$VP_DIR/pack5.job.sh" packs/pack_m2r_gen2.lst
