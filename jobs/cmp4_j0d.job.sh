#!/bin/bash
#SBATCH --partition=8gpus
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=20
#SBATCH --mem=400G
#SBATCH --exclude=25a-hgpn004,25a-hgpn006,25a-hgpn007,25a-hgpn008,25a-hgpn009,25a-hgpn010,25a-hgpn016,25a-hgpn036,25a-hgpn[101-177]
#SBATCH --time=00:25:00
#SBATCH --no-requeue
# 4-GPU comparison J0d: D-only re-smoke with the registered UCX fallback (section 1.4: device->device not on cuda_ipc in J0 990156).
#   XPD_UCX_TLS defaults to cuda_ipc,cuda_copy,sm,self,tcp; (a) warm + solo 64 + r32 x 1000 (x3_pool slices), as J0.
# Scored with mg_cmp4.py kind smoke (D only).
# No set -e / -u (HPC rule).
source "$(dirname "$0")/cmp4_env.sh" 2>/dev/null || source /work/$USER/vp/cmp4_env.sh || exit 1
CPUS=$(taskset -cp $$ | sed 's/.*: //')
WL=a RATES="32" NREQ=1000 TAG=cmp4d ARMS="$ARM_D" XPD_UCX_TLS=${XPD_UCX_TLS:-cuda_ipc,cuda_copy,sm,self,tcp} taskset -c $CPUS bash $VP_DIR/jsrv53.job.sh
echo "== J0d jsrv53 rc=$? $(date +%T)"
[ "${DRYRUN:-0}" = 1 ] && exit 0
O=$VP_DIR/cmp4d_${SLURM_JOB_ID}
$PY $VP_DIR/pd/mg_cmp4.py $O smoke D=$ARM_D > $O/mg_cmp4.txt 2>&1; echo "== mg_cmp4 rc=$?"
grep -E "^FAIL|VALIDITY|\[D\]" $O/mg_cmp4.txt | head -40
echo "== J0d done $(date -Is)"
