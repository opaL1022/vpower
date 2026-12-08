#!/bin/bash
#SBATCH --partition=8gpus
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=24
#SBATCH --mem=400G
#SBATCH --exclude=25a-hgpn004,25a-hgpn006,25a-hgpn007,25a-hgpn008,25a-hgpn009,25a-hgpn010,25a-hgpn016,25a-hgpn036,25a-hgpn[101-177]
#SBATCH --time=02:10:00
#SBATCH --no-requeue
# 4-GPU comparison J2 phase-shift (pd/MULTIGPU_4GPU_COMPARE.md section 3.1): registered rate rule = 0.7 x M's 4-GPU v1 @90%:
#   C phase from J1's (c) run of M (J1_DIR = $VP_DIR/cmp4c_<J1 job>), B phase from an M-only calibration ladder here (b1k: in 512 /
#   out 1024, 8..64 x 1000). Either rate undefined (goodput outside the grid) => stop. Then the trace (6 x ~120 s, C first) is
#   built (mk_phase_trace.py) and M, S, D each run it (WL=ph). DRYRUN=1 uses DRY_RATE_C / DRY_RATE_B (default 8 / 16) and builds
#   the trace for real (CPU only) so the bench lines and dataset sizes are checked.
# No set -e / -u (HPC rule).
source "$(dirname "$0")/cmp4_env.sh" 2>/dev/null || source /work/$USER/vp/cmp4_env.sh || exit 1
J=${SLURM_JOB_ID:-dry$$}; M=/work/$USER/models/Qwen3-30B-A3B-Instruct-2507-FP8
CPUS=$(taskset -cp $$ | sed 's/.*: //')
if [ "${DRYRUN:-0}" != 1 ]; then
  [ -d "${J1_DIR:-}" ] || { echo "FATAL: J1_DIR (M's (c) run dir from J1) missing"; exit 2; }
  RC=$($PY $VP_DIR/pd/ph_rate.py $J1_DIR/$ARM_M.solo.json "$J1_DIR/$ARM_M.r[0-9]*.json" 0.7) || { echo "FATAL: C rate undefined -> stop"; exit 2; }
fi
WL=b1k RATES="8 16 24 32 40 48 56 64" NREQ=1000 TAG=cmp4b ARMS="$ARM_M" taskset -c $CPUS bash $VP_DIR/jsrv53.job.sh
echo "== J2 calibration rc=$? $(date +%T)"
if [ "${DRYRUN:-0}" = 1 ]; then
  RC=${DRY_RATE_C:-8}; RB=${DRY_RATE_B:-16}
else
  RB=$($PY $VP_DIR/pd/ph_rate.py $VP_DIR/cmp4b_$J/$ARM_M.solo.json "$VP_DIR/cmp4b_$J/$ARM_M.r[0-9]*.json" 0.7) || { echo "FATAL: B rate undefined -> stop"; exit 2; }
fi
echo "== phase rates: C $RC req/s, B $RB req/s"
PHD=$VP_DIR/cmp4ph_trace_$J; ( umask 077; mkdir -p $PHD )
$PY $VP_DIR/pd/mk_phase_trace.py $PHD $VP_DIR/x3 $M $RC $RB 120 6 128 1024 9216 || { echo "FATAL: trace build failed"; exit 4; }
WL=ph PH_DIR=$PHD BTO=2400 TAG=cmp4ph ARMS="$ARM_M $ARM_S $ARM_D" BWA_SLO_TPOT=27.2 BWA_SLO_TTFT=831 BWA_SLO_REF=$VP_DIR/cmp4ph_$J/$ARM_M.solo.json taskset -c $CPUS bash $VP_DIR/jsrv53.job.sh
echo "== J2 phase rc=$? $(date +%T)"
[ "${DRYRUN:-0}" = 1 ] && { rm -rf $PHD; exit 0; }
cp $PHD/ph_meta.json $PHD/ph_sched.json $VP_DIR/cmp4ph_$J/
$PY $VP_DIR/pd/mg_cmp4.py $VP_DIR/cmp4ph_$J ph M=$ARM_M S=$ARM_S D=$ARM_D meta=$PHD/ph_meta.json > $VP_DIR/cmp4ph_$J/mg_cmp4.txt 2>&1; echo "== mg_cmp4 ph rc=$?"
$PY $VP_DIR/pd/mg_cmp4.py $VP_DIR/cmp4b_$J smoke M=$ARM_M nreq=warm=64,solo=64$(for r in 8 16 24 32 40 48 56 64; do printf ',r%s=1000' $r; done) > $VP_DIR/cmp4b_$J/mg_cmp4.txt 2>&1
grep -hE "^FAIL|VALIDITY|whole trace" $VP_DIR/cmp4ph_$J/mg_cmp4.txt | head -40
echo "== J2 done $(date -Is)"
