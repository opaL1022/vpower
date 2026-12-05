#!/bin/bash
#SBATCH --partition=8gpus
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=20
#SBATCH --mem=160G
#SBATCH --exclude=25a-hgpn004,25a-hgpn006,25a-hgpn007,25a-hgpn008,25a-hgpn009,25a-hgpn010,25a-hgpn016,25a-hgpn036,25a-hgpn[101-177]
#SBATCH --time=00:36:00
#SBATCH --no-requeue
# G3 generalization test (12-06, coordinator; MEASURE "G3 泛化測試"): M2b v2 unchanged, load shape changed -- long stationary
# segments plus a step down. packs/pack_m2r_gen.lst: g0 (a) rates 13 16 13.0 11 x 2000 requests; g1 (c) 3.5 4.5 3.50 3 x 1000.
# No low-rate grid. "13.0" / "3.50" = the same rate again (distinct output file names). TAG=bJg.
# No set -e / -u (HPC rule).
umask 077
export REF_MS=1.40
VP_DIR="${VP_DIR:-/work/$USER/vp}"
cd "$VP_DIR" || exit 1
exec bash "$VP_DIR/pack5.job.sh" packs/pack_m2r_gen.lst
