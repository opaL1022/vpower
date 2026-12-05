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
# G3 X3 formal (12-05; pd/MEASURE.md "G3 X3"): as bwa_x2ac_pack.job.sh with _kcX3 (bwa_ctrl9.X3) in place of _kcX2; (a) + (c) in one job, 8 GPUs, via
# packs/pack_x3_ac.lst. Per scenario: mixed4096 (v1 solo reference), pd_prio_go, pd_prio_go + X2 (_kcX2: pyhook45 + bwa_ctrl8.X2),
# pd_prio_go + fixed Y1 (_kY1, pyhook41) -- the best fixed setting in (a) (coordinator 12-05: compare BWA with fixed Y1; the second
# pd_prio_go noise arm is dropped, noise floor from 972208 / 972415). Loads as 972415 ((a) 1 2.5 5 8 x300 + 11..16 x1000;
# (c) 0.5 1 1.75 x150 + 3..5 x400). Prerequisite: X2 smoke (bwa_x2sm.job.sh) passed; md5 of pyhook45 / bwa_ctrl7-8 checked.
# No set -e / -u (HPC rule).
umask 077
export REF_MS=1.40
VP_DIR="${VP_DIR:-/work/$USER/vp}"
cd "$VP_DIR" || exit 1
exec bash "$VP_DIR/pack5.job.sh" packs/pack_x3_ac.lst
