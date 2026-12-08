#!/bin/bash
#SBATCH --partition=8gpus
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=24
#SBATCH --mem=400G
#SBATCH --exclude=25a-hgpn004,25a-hgpn006,25a-hgpn007,25a-hgpn008,25a-hgpn009,25a-hgpn010,25a-hgpn016,25a-hgpn036,25a-hgpn[101-177]
#SBATCH --time=00:20:00
#SBATCH --no-requeue
# 4-GPU comparison J2d: client-capacity check before the J2 rerun: M only, b1k r48 / r64 x 1000 with NCLI parallel clients (9.5;
# 991054 was the single-client diagnostic with the 6-CPU client
# (router 4 + bench 2): bench_serving itself pinned at one core). 0.7 x ... rule not applied; nothing here enters the pre-registered table.
# No set -e / -u (HPC rule).
source "$(dirname "$0")/cmp4_env.sh" 2>/dev/null || source /work/$USER/vp/cmp4_env.sh || exit 1
J=${SLURM_JOB_ID:-dry$$}; CPUS=$(taskset -cp $$ | sed 's/.*: //')
WL=b1k RATES="48 64" NREQ=1000 NSOLO=16 TAG=cmp4bd ARMS="$ARM_M" taskset -c $CPUS bash $VP_DIR/jsrv53.job.sh
echo "== J2d rc=$? $(date +%T)"
[ "${DRYRUN:-0}" = 1 ] && exit 0
$PY $VP_DIR/pd/mg_cmp4.py $VP_DIR/cmp4bd_$J smoke M=$ARM_M nreq=warm=64,solo=16,r48=1000,r64=1000 > $VP_DIR/cmp4bd_$J/mg_cmp4.txt 2>&1
grep -E "client CPU|cores used|clients,|^FAIL|VALIDITY" $VP_DIR/cmp4bd_$J/mg_cmp4.txt
