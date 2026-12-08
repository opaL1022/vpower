#!/bin/bash
#SBATCH --partition=8gpus
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=20
#SBATCH --mem=400G
#SBATCH --exclude=25a-hgpn004,25a-hgpn006,25a-hgpn007,25a-hgpn008,25a-hgpn009,25a-hgpn010,25a-hgpn016,25a-hgpn036,25a-hgpn[101-177]
#SBATCH --time=00:55:00
#SBATCH --no-requeue
# 4-GPU comparison J0 smoke (pd/MULTIGPU_4GPU_COMPARE.md sections 4.3 / 4.4): D (cross-GPU disagg, UCX protocol info) first, then
# M and S (2 x TP2 behind sglang_router), each (a) warm + solo 64 + r32 x 1000 (x3_pool slices). Score: mg_cmp4.py kind smoke.
# XPD_UCX_TLS (optional) = the registered fallback cuda_ipc,cuda_copy,sm,self,tcp if the first smoke shows no cuda_ipc.
# No set -e / -u (HPC rule).
source "$(dirname "$0")/cmp4_env.sh" 2>/dev/null || source /work/$USER/vp/cmp4_env.sh || exit 1
CPUS=$(taskset -cp $$ | sed 's/.*: //')
WL=a RATES="32" NREQ=1000 TAG=cmp4s ARMS="$ARM_D $ARM_M $ARM_S" BWA_SLO_TPOT=26.1 BWA_SLO_TTFT=245 BWA_SLO_REF=$VP_DIR/cmp4s_${SLURM_JOB_ID}/$ARM_M.solo.json taskset -c $CPUS bash $VP_DIR/jsrv53.job.sh
echo "== J0 jsrv53 rc=$? $(date +%T)"
[ "${DRYRUN:-0}" = 1 ] && exit 0
O=$VP_DIR/cmp4s_${SLURM_JOB_ID}
$PY $VP_DIR/pd/mg_cmp4.py $O smoke M=$ARM_M S=$ARM_S D=$ARM_D > $O/mg_cmp4.txt 2>&1; echo "== mg_cmp4 rc=$?"
grep -E "^FAIL|VALIDITY|\[D\]" $O/mg_cmp4.txt | head -40
echo "== J0 done $(date -Is)"
