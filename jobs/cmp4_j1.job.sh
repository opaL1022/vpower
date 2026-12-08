#!/bin/bash
#SBATCH --partition=8gpus
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=20
#SBATCH --mem=400G
#SBATCH --exclude=25a-hgpn004,25a-hgpn006,25a-hgpn007,25a-hgpn008,25a-hgpn009,25a-hgpn010,25a-hgpn016,25a-hgpn036,25a-hgpn[101-177]
#SBATCH --time=03:15:00
#SBATCH --no-requeue
# 4-GPU comparison J1 main table (pd/MULTIGPU_4GPU_COMPARE.md sections 4.1-4.4): (a) M, S, D at 16..64 x 2000; (c) M, S, D at
# 4..16 x 1200 (x3_pool2 slices); then M' = M again on (a) (time-trend bookend). Each arm restarts its servers. XPD_UCX_TLS as J0 decided.
# No set -e / -u (HPC rule).
source "$(dirname "$0")/cmp4_env.sh" 2>/dev/null || source /work/$USER/vp/cmp4_env.sh || exit 1
export POOLPFX=x3_pool2
CPUS=$(taskset -cp $$ | sed 's/.*: //')
WL=a RATES="16 24 32 40 48 56 64" NREQ=2000 TAG=cmp4a ARMS="$ARM_M $ARM_S $ARM_D" BWA_SLO_TPOT=26.1 BWA_SLO_TTFT=245 BWA_SLO_REF=$VP_DIR/cmp4a_${SLURM_JOB_ID}/$ARM_M.solo.json taskset -c $CPUS bash $VP_DIR/jsrv53.job.sh
echo "== J1 (a) rc=$? $(date +%T)"
WL=c RATES="4 6 8 10 12 14 16" NREQ=1200 TAG=cmp4c ARMS="$ARM_M $ARM_S $ARM_D" BWA_SLO_TPOT=27.2 BWA_SLO_TTFT=831 BWA_SLO_REF=$VP_DIR/cmp4c_${SLURM_JOB_ID}/$ARM_M.solo.json taskset -c $CPUS bash $VP_DIR/jsrv53.job.sh
echo "== J1 (c) rc=$? $(date +%T)"
WL=a RATES="16 24 32 40 48 56 64" NREQ=2000 TAG=cmp4a SUBID=_mp ARMS="$ARM_MP" taskset -c $CPUS bash $VP_DIR/jsrv53.job.sh
echo "== J1 (a) M' rc=$? $(date +%T)"
[ "${DRYRUN:-0}" = 1 ] && exit 0
J=$SLURM_JOB_ID
$PY $VP_DIR/pd/mg_cmp4.py $VP_DIR/cmp4a_$J a M=$ARM_M S=$ARM_S D=$ARM_D > $VP_DIR/cmp4a_$J/mg_cmp4.txt 2>&1; echo "== mg_cmp4 (a) rc=$?"
$PY $VP_DIR/pd/mg_cmp4.py $VP_DIR/cmp4c_$J c M=$ARM_M S=$ARM_S D=$ARM_D > $VP_DIR/cmp4c_$J/mg_cmp4.txt 2>&1; echo "== mg_cmp4 (c) rc=$?"
$PY $VP_DIR/pd/mg_cmp4.py $VP_DIR/cmp4a_${J}_mp a M=$ARM_MP > $VP_DIR/cmp4a_${J}_mp/mg_cmp4.txt 2>&1; echo "== mg_cmp4 (a) M' rc=$?"
grep -hE "^FAIL|VALIDITY" $VP_DIR/cmp4[ac]_$J*/mg_cmp4.txt | head -40
echo "== J1 done $(date -Is)"
