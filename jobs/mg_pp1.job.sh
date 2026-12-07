#!/bin/bash
#SBATCH --partition=8gpus
#SBATCH --account=<project>
#SBATCH --nodes=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=10
#SBATCH --mem=200G
#SBATCH --exclude=25a-hgpn004,25a-hgpn006,25a-hgpn007,25a-hgpn008,25a-hgpn009,25a-hgpn010,25a-hgpn016,25a-hgpn036,25a-hgpn[101-177]
#SBATCH --time=03:00:00
#SBATCH --no-requeue
# PP evaluation baseline (pd/MULTIGPU_PP.md): ONE GPU pair, arms sequential on the same pair:
#   per workload: [1] PP2 mixed (TP=1, --pp-size 2)  [2] TP2 mixed  [3] TP2 mixed --disable-overlap-schedule (attribution:
#   PP forces overlap off). Workload (a) 8..32 x 1000 req, then (c) 2..8 x 600 req (same grid / seeds / prompt slices as
#   978755). Same env as 978755 slot A minus the TP2 probe/exit switches (pyhook46 rank check assumes identical rank work);
#   hook = frozen copy of pyhook41 (pp_hook41) for every arm. Fail-fast: if the PP arm of (a) is not healthy or its warm
#   bench fails, the job stops before the TP2 arms (the PP-does-not-start case is reported, not fixed).
# DRYRUN=1 (on the login node): print the effective env / server args of every arm, launch nothing.
# No set -e / -u (HPC rule).
umask 077
VP_DIR="${VP_DIR:-/work/$USER/vp}"
cd "$VP_DIR" || exit 1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
echo "== mg_pp1 $(hostname) $(date -Is) CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}"
md5sum $VP_DIR/pp_hook41/*.py $VP_DIR/jsrv_pp.job.sh $VP_DIR/jsrvm_pp.job.sh | sed "s#$HOME#~#g; s/^/   /"
[ "${DRYRUN:-0}" = 1 ] || nvidia-smi --query-gpu=index,clocks_event_reasons.active,temperature.gpu,power.draw --format=csv,noheader | sed 's/^/   idle: /'
export HOOK=pp_hook41 JSRV=jsrv_pp.job.sh
export TEXT=1 TEXTPOOL=1 VP_DG_SMS_TABLE=1 MAXRUN=256 MOECFG=/work/$USER/vp/moecfg_tuned VP_PD_ADAPT_T=5
export HWAIT=1500 SRV_TO=3000 BTO=900 LPCHECK=0 NSOLO=64 GPU_LMS=200
FZ="--enforce-disable-flashinfer-allreduce-fusion"
G=${CUDA_VISIBLE_DEVICES:-0,1}
run() {   # run <tag> <wl> <tp> <srv_xargs> <arms>
  if [ $2 = a ]; then r="8 12 16 20 24 28 32"; n=1000; else r="2 3 4 5 6 7 8"; n=600; fi
  echo "== $1 wl $2 tp $3 xargs '$4' arms '$5' start $(date +%T)"
  CUDA_VISIBLE_DEVICES=$G TP=$3 SRV_XARGS="$4" TAG=$1 WLS=$2 RATES_a="$r" RATES_c="$r" NREQ=$n ARMS="$5" \
    bash $VP_DIR/jsrvm_pp.job.sh > $VP_DIR/${1}_${SLURM_JOB_ID:-dry}_$2.out 2>&1
  echo "   rc=$? $(date +%T)"
  grep -ah " rc=\|healthy=\|FATAL\|HEALTH\|env: \|gen: " $VP_DIR/${1}_${SLURM_JOB_ID:-dry}_$2.out | cut -c1-600 | sed 's/^/   /'
}
for wl in a c; do
  run mgppP $wl 1 "$FZ --pp-size 2" "mixed4096_p256"
  if [ "${DRYRUN:-0}" != 1 ] && [ $wl = a ]; then
    f=$VP_DIR/mgppP_${SLURM_JOB_ID}_a.out
    grep -aq "healthy=1" $f && grep -aq "mixed4096_p256.warm rc=0" $f || { echo "== STOP: PP arm did not come up / warm failed -> no TP2 arms"; exit 6; }
  fi
  run mgppT $wl 2 "$FZ" "mixed4096_p256 mixed4096_noov_p256"
done
echo "== mg_pp1 done $(date -Is)"
